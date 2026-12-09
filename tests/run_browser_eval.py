"""End-to-end browser evaluation, Python-vs-Browser parity, edge-case suite, and screenshots.

Supports three modes via --phase:
  - browser     : Serve space/ locally and run headless Chrome (Playwright) on
                  demo_150.csv, data/to_label.csv, optional roman_urdu_placeholder.csv,
                  and all 8 browser edge-case tests. Saves per-review CSV outputs,
                  results/edge_case_tests_browser.md, and results/screenshots_browser/*.png.
  - parity-eval : Run the Python reference pipeline on the same reviews, compare
                  Python vs. Browser parity (sentiment & per-theme agreement + diffs),
                  and write results/eval_browser.md with the same tables as evaluate.py.
  - all         : Run both phases sequentially (requires both Playwright and pipeline deps).
"""

from __future__ import annotations

import argparse
import csv
import functools
import http.server
import json
import tempfile
import threading
import time
from pathlib import Path

SPACE_DIR = Path("space")
RESULTS_DIR = Path("results")
SCREENSHOT_DIR = RESULTS_DIR / "screenshots_browser"

TO_LABEL_PATH = Path("data/to_label.csv")
DEMO_150_PATH = Path("data/demo_150.csv")
STRESS_5000_PATH = Path("data/stress_5000.csv")
ROMAN_URDU_PATH = Path("data/roman_urdu_placeholder.csv")

BROWSER_OUT_TO_LABEL = RESULTS_DIR / "browser_outputs_to_label.csv"
BROWSER_OUT_DEMO = RESULTS_DIR / "browser_outputs_demo_150.csv"
BROWSER_OUT_ROMAN = RESULTS_DIR / "browser_outputs_roman_urdu.csv"
BROWSER_META_PATH = RESULTS_DIR / "browser_run_meta.json"
EDGE_OUT_MD = RESULTS_DIR / "edge_case_tests_browser.md"
EVAL_BROWSER_MD = RESULTS_DIR / "eval_browser.md"


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass


def start_static_server(directory: Path, port: int = 8766) -> tuple[http.server.ThreadingHTTPServer, threading.Thread]:
    handler = functools.partial(_QuietHandler, directory=str(directory.resolve()))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def save_rows_csv(path: Path, rows: list[dict], extra_ids: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["review_id", "review", "sentiment", "sentiment_confidence", "neg_score", "pos_score", "themes"]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for idx, r in enumerate(rows):
            rid = extra_ids[idx] if (extra_ids and idx < len(extra_ids)) else f"ROW{idx + 1:03d}"
            themes_list = r.get("themesList") or []
            writer.writerow(
                {
                    "review_id": rid,
                    "review": r["review"],
                    "sentiment": r["sentiment"],
                    "sentiment_confidence": r["confidence"],
                    "neg_score": r["negScore"],
                    "pos_score": r["posScore"],
                    "themes": "; ".join(themes_list),
                }
            )


def run_browser_phase(port: int = 8766) -> None:
    from playwright.sync_api import sync_playwright

    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    server, _ = start_static_server(SPACE_DIR, port=port)
    url = f"http://127.0.0.1:{port}/"
    meta: dict = {}
    edge_results: list[dict] = []
    console_errors: list[str] = []
    page_errors: list[str] = []
    hf_network_bytes = 0

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # Prepare temporary CSV fixtures for browser edge cases
            empty_csv = tmp / "empty.csv"
            empty_csv.write_bytes(b"")

            header_only_csv = tmp / "header_only.csv"
            header_only_csv.write_text("review,date,branch\n", encoding="utf-8")

            missing_col_csv = tmp / "missing_col.csv"
            missing_col_csv.write_text("customer_id,city,rating\n101,Phoenix,5\n102,Austin,2\n", encoding="utf-8")

            alt_text_csv = tmp / "alt_text_col.csv"
            alt_text_csv.write_text(
                'text,date\n'
                '"Delicious tacos and super friendly waiter!",2025-05-01\n'
                '"Wait time was awful and food arrived cold.",2025-05-02\n',
                encoding="utf-8",
            )

            accented_cp1252_csv = tmp / "accented_cp1252.csv"
            accented_cp1252_csv.write_bytes(
                (
                    'review\n'
                    '"The cr\u00e8me br\u00fbl\u00e9e at this caf\u00e9 was \u201camazing\u201d \u2014 waiter was polite!"\n'
                    '"Overpriced entr\u00e9e, won\u2019t return."\n'
                ).encode("cp1252")
            )

            long_500_text = (
                "START_OPENING We arrived early for dinner and the restaurant looked lovely. "
                + ("The menu had many pasta, salad, pizza, and soup options for our group of four. " * 32)
                + "Unfortunately we waited over an hour, the server forgot our fries, and the bill was overpriced. END_VERDICT"
            )
            long_500_csv = tmp / "long_500_words.csv"
            long_500_csv.write_text(f'review\n"{long_500_text}"\n', encoding="utf-8")

            blank_dup_csv = tmp / "blank_and_dup.csv"
            blank_dup_csv.write_text(
                'review\n'
                '"Great burger and fries, friendly server!"\n'
                '""\n'
                '"   "\n'
                '"Great burger and fries, friendly server!"\n'
                '"Delivery was late and the pizza arrived cold."\n'
                '\n'
                '"Delivery was late and the pizza arrived cold."\n',
                encoding="utf-8",
            )

            with sync_playwright() as p:
                browser = p.chromium.launch(channel="chrome", headless=True)
                context = browser.new_context(viewport={"width": 1440, "height": 960}, accept_downloads=True)
                page = context.new_page()

                page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
                page.on("pageerror", lambda e: page_errors.append(str(e)))

                def on_resp(resp):
                    nonlocal hf_network_bytes
                    if ("huggingface.co" in resp.url or "hf.co" in resp.url) and resp.status == 200:
                        cl = resp.headers.get("content-length")
                        if cl and cl.isdigit():
                            hf_network_bytes += int(cl)

                page.on("response", on_resp)

                # --- Screenshot 1: Landing page ---
                page.goto(url, wait_until="networkidle", timeout=60_000)
                page.locator("h1").wait_for(timeout=15_000)
                page.wait_for_timeout(400)
                page.screenshot(path=str(SCREENSHOT_DIR / "01_landing.png"), full_page=True)
                print("[Browser 1/5] Captured 01_landing.png", flush=True)

                # --- Run 1: demo_150.csv (fresh cache: download + ETA + results + download button) ---
                page.locator("#sample-btn").click()
                saw_dl = False
                saw_eta = False
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < 360.0:
                    if not page.locator("#results-section").evaluate("el => el.classList.contains('hidden')"):
                        break
                    if not page.locator("#error-banner").evaluate("el => el.classList.contains('hidden')"):
                        raise RuntimeError(f"Demo run failed: {page.locator('#error-banner').inner_text()}")
                    if not page.locator("#progress-panel").evaluate("el => el.classList.contains('hidden')"):
                        ptitle = page.locator("#progress-title").inner_text()
                        if not saw_dl and "Downloading AI models" in ptitle:
                            saw_dl = True
                            page.wait_for_timeout(1500)
                            page.screenshot(path=str(SCREENSHOT_DIR / "02_model_download.png"), full_page=False)
                            print(f"[Browser 2/5] Captured 02_model_download.png: {ptitle}", flush=True)
                        if not saw_eta and "Analyzing sentiment" in ptitle and "left" in ptitle and "estimating" not in ptitle:
                            saw_eta = True
                            page.screenshot(path=str(SCREENSHOT_DIR / "03_progress_eta.png"), full_page=False)
                            print(f"[Browser 2/5] Captured 03_progress_eta.png: {ptitle}", flush=True)
                    page.wait_for_timeout(500)

                page.locator("#results-section:not(.hidden)").wait_for(timeout=180_000)
                page.wait_for_timeout(1000)
                page.screenshot(path=str(SCREENSHOT_DIR / "04_results_charts.png"), full_page=True)

                demo_metrics = page.evaluate("() => window.__FEEDBACK_RADAR_LAST_RUN__")
                demo_rows = page.evaluate("() => window.__FEEDBACK_RADAR_LAST_ROWS__")
                save_rows_csv(BROWSER_OUT_DEMO, demo_rows)

                # Capture download section & verify downloaded CSV filename
                page.locator("#download-btn").scroll_into_view_if_needed()
                page.wait_for_timeout(300)
                page.screenshot(path=str(SCREENSHOT_DIR / "05_download_ready.png"), full_page=False)
                with page.expect_download(timeout=20_000) as dl_info:
                    page.locator("#download-btn").click()
                dl_name = dl_info.value.suggested_filename
                assert dl_name == "feedback_radar_results.csv", f"Unexpected download name: {dl_name}"
                print(
                    f"[Browser 3/5] demo_150.csv done: {len(demo_rows)} rows, "
                    f"infer={demo_metrics['inferSec']:.2f}s ({demo_metrics['secPer100']:.2f}s/100), "
                    f"firstLoad={demo_metrics['loadInfo']['firstLoadMs']/1000:.2f}s, "
                    f"dl='{dl_name}'",
                    flush=True,
                )

                # --- Run 2: data/to_label.csv (60 labeled reviews) ---
                with TO_LABEL_PATH.open("r", encoding="utf-8", newline="") as fh:
                    to_label_ids = [r["review_id"] for r in csv.DictReader(fh)]

                prev_count = demo_metrics["rows"]
                page.locator("#csv-input").set_input_files(str(TO_LABEL_PATH.resolve()))
                page.locator("#analyze-btn").click()
                page.wait_for_function(
                    f"() => window.__FEEDBACK_RADAR_LAST_RUN__ && window.__FEEDBACK_RADAR_LAST_RUN__.rows === {len(to_label_ids)} && document.getElementById('progress-panel').classList.contains('hidden')",
                    timeout=240_000,
                )
                page.wait_for_timeout(600)
                tl_metrics = page.evaluate("() => window.__FEEDBACK_RADAR_LAST_RUN__")
                tl_rows = page.evaluate("() => window.__FEEDBACK_RADAR_LAST_ROWS__")
                save_rows_csv(BROWSER_OUT_TO_LABEL, tl_rows, extra_ids=to_label_ids)
                print(
                    f"[Browser 4/5] data/to_label.csv done: {len(tl_rows)} rows, "
                    f"infer={tl_metrics['inferSec']:.2f}s ({tl_metrics['secPer100']:.2f}s/100)",
                    flush=True,
                )

                # Optional Roman Urdu file
                roman_metrics = None
                if ROMAN_URDU_PATH.exists():
                    with ROMAN_URDU_PATH.open("r", encoding="utf-8", newline="") as fh:
                        ru_raw = list(csv.DictReader(fh))
                    if len(ru_raw) > 0:
                        page.locator("#csv-input").set_input_files(str(ROMAN_URDU_PATH.resolve()))
                        page.locator("#analyze-btn").click()
                        page.wait_for_function(
                            f"() => window.__FEEDBACK_RADAR_LAST_RUN__?.rows === {len(ru_raw)} && document.getElementById('progress-panel').classList.contains('hidden')",
                            timeout=180_000,
                        )
                        page.wait_for_timeout(500)
                        roman_metrics = page.evaluate("() => window.__FEEDBACK_RADAR_LAST_RUN__")
                        roman_rows = page.evaluate("() => window.__FEEDBACK_RADAR_LAST_ROWS__")
                        save_rows_csv(BROWSER_OUT_ROMAN, roman_rows)
                        print(f"[Browser] roman_urdu_placeholder.csv done: {len(roman_rows)} rows", flush=True)

                meta = {
                    "first_load_sec": demo_metrics["loadInfo"]["firstLoadMs"] / 1000.0,
                    "worker_downloaded_mb": demo_metrics["loadInfo"]["downloadedBytes"] / (1024 * 1024),
                    "network_hf_mb": hf_network_bytes / (1024 * 1024),
                    "demo_150": demo_metrics,
                    "to_label_60": tl_metrics,
                    "roman_urdu": roman_metrics,
                    "console_errors": console_errors,
                    "page_errors": page_errors,
                }

                # --- Run 3: All 8 Browser Edge-Case Tests ---
                print("[Browser 5/5] Running 8 browser edge-case tests...", flush=True)

                def run_expect_error(case_name: str, file_path: Path, screenshot_name: str | None = None):
                    t_s = time.perf_counter()
                    page.locator("#csv-input").set_input_files(str(file_path.resolve()))
                    page.locator("#analyze-btn").click()
                    page.locator("#error-banner:not(.hidden)").wait_for(timeout=20_000)
                    page.wait_for_timeout(250)
                    msg = page.locator("#error-banner").inner_text().strip()
                    cleared = page.locator("#results-section").evaluate("el => el.classList.contains('hidden')")
                    if screenshot_name:
                        page.screenshot(path=str(SCREENSHOT_DIR / screenshot_name), full_page=False)
                    edge_results.append(
                        {
                            "case": case_name,
                            "status": "PASS (rejected cleanly)" if cleared else "FAIL (stale results visible)",
                            "time": f"{time.perf_counter() - t_s:.2f}s",
                            "message": f"{msg} (old_results_cleared={cleared})",
                        }
                    )
                    print(f"  [{edge_results[-1]['status']}] {case_name} -> {msg}", flush=True)

                def run_expect_success(
                    case_name: str,
                    file_path: Path,
                    expected_rows: int,
                    timeout_ms: int = 120_000,
                    extra_check=None,
                ):
                    t_s = time.perf_counter()
                    # Clear marker so we know when the new run finishes
                    page.evaluate("() => { window.__FEEDBACK_RADAR_LAST_RUN__ = null; }")
                    page.locator("#csv-input").set_input_files(str(file_path.resolve()))
                    page.locator("#analyze-btn").click()
                    page.wait_for_function(
                        "() => window.__FEEDBACK_RADAR_LAST_RUN__ !== null && document.getElementById('progress-panel').classList.contains('hidden')",
                        timeout=timeout_ms,
                    )
                    page.wait_for_timeout(400)
                    dt = time.perf_counter() - t_s
                    run_info = page.evaluate("() => window.__FEEDBACK_RADAR_LAST_RUN__")
                    run_rows = page.evaluate("() => window.__FEEDBACK_RADAR_LAST_ROWS__")
                    notices = (
                        page.locator("#run-notices").inner_text().strip().replace("\n", " | ")
                        if not page.locator("#run-notices").evaluate("el => el.classList.contains('hidden')")
                        else "(none)"
                    )
                    trend_vis = not page.locator("#trend-card").evaluate("el => el.classList.contains('hidden')")
                    status = "PASS" if run_info["rows"] == expected_rows else f"FAIL (got {run_info['rows']} rows)"
                    extra_note = ""
                    if extra_check is not None:
                        ok, note = extra_check(notices, run_rows, trend_vis)
                        if not ok:
                            status = f"FAIL ({note})"
                        extra_note = f"; {note}"
                    edge_results.append(
                        {
                            "case": case_name,
                            "status": status,
                            "time": f"{run_info['inferSec']:.2f}s (wall {dt:.2f}s)",
                            "message": f"rows={run_info['rows']}, notices=[{notices}]{extra_note}",
                        }
                    )
                    print(f"  [{status}] {case_name} ({run_info['inferSec']:.2f}s) -> notices=[{notices}]{extra_note}", flush=True)

                # Edge 1, 2, 3: bad inputs (run missing_col right after valid to_label run so we verify clearing!)
                run_expect_error("3. Missing review column", missing_col_csv, screenshot_name="06_bad_file_error.png")
                run_expect_error("1. Empty CSV (0 bytes)", empty_csv)
                run_expect_error("2. Header-only CSV (0 rows)", header_only_csv)

                # Edge 4: Alternate column "text"
                run_expect_success(
                    '4. Accepted alternate column ("text")',
                    alt_text_csv,
                    expected_rows=2,
                    extra_check=lambda notices, rows, tv: (tv, f"trend_chart_visible={tv}"),
                )

                # Edge 5: Accented text (CP1252) WITHOUT false non-English warning!
                run_expect_success(
                    "5. Accented text (CP1252, no false non-English warning)",
                    accented_cp1252_csv,
                    expected_rows=2,
                    extra_check=lambda notices, rows, tv: (
                        ("CP1252" in notices) and ("Language warning" not in notices),
                        f"cp1252_decoded={'CP1252' in notices}, false_non_english={'Language warning' in notices}",
                    ),
                )

                # Edge 6: 500-word review
                run_expect_success(
                    f"6. Long review ({len(long_500_text.split())} words)",
                    long_500_csv,
                    expected_rows=1,
                    extra_check=lambda notices, rows, tv: (
                        "256 tokens" in notices,
                        f"sentiment={rows[0]['sentiment']}, themes={rows[0]['themesList']}",
                    ),
                )

                # Edge 8: Blank and duplicate rows (before 5,000-row run)
                run_expect_success(
                    "8. Blank rows & duplicate rows",
                    blank_dup_csv,
                    expected_rows=4,
                    extra_check=lambda notices, rows, tv: (
                        ("Skipped" in notices and "blank review row(s)." in notices),
                        "blank rows dropped with notice, duplicates kept",
                    ),
                )

                # Edge 7: 5,000-row stress file (capped to 500 rows in browser)
                print("  Running edge test 7: data/stress_5000.csv (5,000 rows -> 500-row browser cap)...", flush=True)
                run_expect_success(
                    "7. 5,000-row file (data/stress_5000.csv, 500-row cap)",
                    STRESS_5000_PATH,
                    expected_rows=500,
                    timeout_ms=600_000,
                    extra_check=lambda notices, rows, tv: (
                        "500 of 5,000" in notices,
                        "row_cap_notice_verified=True",
                    ),
                )

                browser.close()

        # Sort edge results numerically 1..8
        edge_results.sort(key=lambda r: int(r["case"].split(".")[0]))
        meta["console_errors"] = console_errors
        meta["page_errors"] = page_errors
        BROWSER_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        # Write results/edge_case_tests_browser.md
        md_lines = [
            "# Browser App Edge-Case & Scale Test Results",
            "",
            "Executed directly against `space/index.html` in **headless Chrome** (Playwright) running quantized ONNX models (`Xenova/distilbert-base-uncased-finetuned-sst-2-english` `q8` + `Xenova/all-MiniLM-L6-v2` `q8`) in a Web Worker.",
            "",
            "| Test Case | Status | Browser Time | Actual On-Screen Message / Result |",
            "| :--- | :--- | ---: | :--- |",
        ]
        for r in edge_results:
            safe_msg = r["message"].replace("|", "\\|").replace("\n", " ")
            md_lines.append(f"| {r['case']} | **{r['status']}** | {r['time']} | {safe_msg} |")
        md_lines.extend(
            [
                "",
                f"- **Console errors:** `{len(console_errors)}`",
                f"- **Page errors:** `{len(page_errors)}`",
                "",
            ]
        )
        EDGE_OUT_MD.write_text("\n".join(md_lines), encoding="utf-8")
        print(f"Saved {EDGE_OUT_MD} and {BROWSER_META_PATH}", flush=True)
    finally:
        server.shutdown()


def run_parity_and_eval_phase() -> None:
    import pandas as pd
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

    from evaluate import (
        MIN_RELIABLE_SUPPORT,
        SENTIMENT_CLASSES,
        compute_theme_metrics,
        load_strict_labeled_csv,
        parse_theme_labels,
    )
    from pipeline import (
        DEFAULT_SENTIMENT_MODEL,
        DELIVERY_HYBRID_THRESHOLD,
        DISTILBERT_NEUTRAL_THRESHOLD,
        MAX_TOKEN_LENGTH,
        METHOD,
        SENTENCE_SIMILARITY_THRESHOLD,
        THEME_NAMES,
        clear_sentence_cache,
        load_sentiment_model,
        load_theme_model,
        predict_sentiment,
        predict_themes_detailed,
    )

    meta = json.loads(BROWSER_META_PATH.read_text(encoding="utf-8"))
    br_tl = pd.read_csv(BROWSER_OUT_TO_LABEL, keep_default_na=False)
    br_demo = pd.read_csv(BROWSER_OUT_DEMO, keep_default_na=False)
    true_tl = load_strict_labeled_csv(TO_LABEL_PATH, require_themes=True)
    demo_df = pd.read_csv(DEMO_150_PATH, keep_default_na=False)

    assert len(br_tl) == len(true_tl) == 60
    assert len(br_demo) == len(demo_df) == 150

    load_sentiment_model(DEFAULT_SENTIMENT_MODEL)
    load_theme_model()

    def run_python_on(texts: list[str]) -> tuple[dict, list[list[str]]]:
        sent = predict_sentiment(
            texts,
            model_name=DEFAULT_SENTIMENT_MODEL,
            neutral_threshold=DISTILBERT_NEUTRAL_THRESHOLD,
            max_length=MAX_TOKEN_LENGTH,
            head_tail=True,
        )
        clear_sentence_cache()
        themes, _, _ = predict_themes_detailed(texts, method=METHOD, use_cache=False)
        return sent, themes

    print("Running Python reference pipeline on to_label.csv (60) and demo_150.csv (150) for parity...", flush=True)
    py_tl_sent, py_tl_themes = run_python_on(true_tl["review"].tolist())
    py_demo_sent, py_demo_themes = run_python_on(demo_df["review"].tolist())

    def parse_semi_themes(s: str) -> set[str]:
        return {p.strip() for p in str(s).split(";") if p.strip()}

    def compute_parity(
        dataset_label: str,
        ids: list[str],
        reviews: list[str],
        py_sent: dict,
        py_themes: list[list[str]],
        br_df: pd.DataFrame,
    ) -> dict:
        n = len(reviews)
        br_sent = br_df["sentiment"].tolist()
        br_conf = [float(x) for x in br_df["sentiment_confidence"].tolist()]
        br_themes = [parse_semi_themes(s) for s in br_df["themes"].tolist()]
        py_tsets = [set(lst) for lst in py_themes]

        sent_matches = sum(1 for a, b in zip(py_sent["sentiment"], br_sent) if a == b)
        sent_agree_pct = sent_matches / n * 100.0

        per_theme_agree = {}
        for t in THEME_NAMES:
            agree = sum(1 for pt, bt in zip(py_tsets, br_themes) if (t in pt) == (t in bt))
            per_theme_agree[t] = (agree, n, agree / n * 100.0)

        diffs: list[dict] = []
        for i in range(n):
            s_diff = py_sent["sentiment"][i] != br_sent[i]
            t_diff = py_tsets[i] != br_themes[i]
            if s_diff or t_diff:
                diffs.append(
                    {
                        "id": ids[i],
                        "preview": " ".join(reviews[i].split())[:130],
                        "sent_diff": s_diff,
                        "py_sent": f"{py_sent['sentiment'][i]} ({py_sent['confidence'][i]:.3f})",
                        "br_sent": f"{br_sent[i]} ({br_conf[i]:.3f})",
                        "py_themes": ", ".join(sorted(py_tsets[i])) or "(none)",
                        "br_themes": ", ".join(sorted(br_themes[i])) or "(none)",
                    }
                )
        return {
            "label": dataset_label,
            "n": n,
            "sent_matches": sent_matches,
            "sent_agree_pct": sent_agree_pct,
            "per_theme_agree": per_theme_agree,
            "diffs": diffs,
        }

    par_tl = compute_parity(
        "data/to_label.csv (60)",
        true_tl["review_id"].tolist(),
        true_tl["review"].tolist(),
        py_tl_sent,
        py_tl_themes,
        br_tl,
    )
    par_demo = compute_parity(
        "data/demo_150.csv (150)",
        [f"D{i + 1:03d}" for i in range(len(demo_df))],
        demo_df["review"].tolist(),
        py_demo_sent,
        py_demo_themes,
        br_demo,
    )
    combined_sent_matches = par_tl["sent_matches"] + par_demo["sent_matches"]
    combined_n = par_tl["n"] + par_demo["n"]
    combined_sent_pct = combined_sent_matches / combined_n * 100.0

    # --- Browser Evaluation on the 60 Labels ---
    y_true_sent = true_tl["true_sentiment"].tolist()
    y_br_sent = br_tl["sentiment"].tolist()
    sent_acc = float(accuracy_score(y_true_sent, y_br_sent))
    sent_macro_f1 = float(f1_score(y_true_sent, y_br_sent, labels=SENTIMENT_CLASSES, average="macro", zero_division=0))
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true_sent, y_br_sent, labels=SENTIMENT_CLASSES, zero_division=0
    )
    cm = confusion_matrix(y_true_sent, y_br_sent, labels=SENTIMENT_CLASSES)

    true_tsets = [parse_theme_labels(raw)[0] for raw in true_tl["true_themes"].tolist()]
    br_tsets = [parse_semi_themes(raw) for raw in br_tl["themes"].tolist()]
    theme_rows, theme_summary = compute_theme_metrics(true_tsets, br_tsets)

    # Optional Roman Urdu browser eval
    roman_section: list[str] = []
    if BROWSER_OUT_ROMAN.exists() and meta.get("roman_urdu"):
        from pipeline.validate import estimate_non_english_ratio

        ru_true = load_strict_labeled_csv(ROMAN_URDU_PATH, require_themes=False)
        ru_br = pd.read_csv(BROWSER_OUT_ROMAN, keep_default_na=False)
        ru_y_true = ru_true["true_sentiment"].tolist()
        ru_y_pred = ru_br["sentiment"].tolist()
        ru_acc = float(accuracy_score(ru_y_true, ru_y_pred))
        ru_f1 = float(
            f1_score(ru_y_true, ru_y_pred, labels=SENTIMENT_CLASSES, average="macro", zero_division=0)
        )
        ru_p, ru_r, ru_f1_cls, ru_sup = precision_recall_fscore_support(
            ru_y_true, ru_y_pred, labels=SENTIMENT_CLASSES, zero_division=0
        )
        ru_cm = confusion_matrix(ru_y_true, ru_y_pred, labels=SENTIMENT_CLASSES)
        ru_py_sent = predict_sentiment(
            ru_true["review"].tolist(),
            model_name=DEFAULT_SENTIMENT_MODEL,
            max_length=MAX_TOKEN_LENGTH,
            head_tail=True,
        )
        ru_parity_n = sum(1 for a, b in zip(ru_py_sent["sentiment"], ru_y_pred) if a == b)
        ru_non_en_ratio = estimate_non_english_ratio(ru_true["review"].tolist())
        ru_warn_triggered = ru_non_en_ratio >= 0.30
        roman_section = [
            "| Dataset | Rows | Accuracy | Macro-F1 | Delta vs. English Accuracy |",
            "| :--- | ---: | ---: | ---: | ---: |",
            f"| English (`data/to_label.csv`) | 60 | {sent_acc:.3f} | {sent_macro_f1:.3f} | — |",
            f"| Roman Urdu (`data/roman_urdu_placeholder.csv`) | {len(ru_true)} | {ru_acc:.3f} | {ru_f1:.3f} | {ru_acc - sent_acc:+.3f} (Macro-F1 {ru_f1 - sent_macro_f1:+.3f}) |",
            "",
            f"- **Browser runtime:** `{meta['roman_urdu'].get('inferSec', 0.0):.2f}s` (`{meta['roman_urdu'].get('secPer100', 0.0):.2f}s / 100 reviews`)",
            f"- **Python FP32 vs. Browser ONNX `q8` sentiment parity (Roman Urdu):** **{ru_parity_n} / {len(ru_true)} ({ru_parity_n / len(ru_true) * 100:.1f}%)**",
            f"- **Automatic non-English detector:** `{ru_non_en_ratio * 100:.0f}%` flagged non-English (UI warning triggered: **{'Yes' if ru_warn_triggered else 'No'}**).",
            "",
            "### Roman Urdu Per-Class Precision, Recall & F1 (Browser ONNX)",
            "",
            "| Class | Support | Precision | Recall | F1 |",
            "| :--- | ---: | ---: | ---: | ---: |",
            *[
                f"| {cls_name} | {int(ru_sup[idx])} | {ru_p[idx]:.3f} | {ru_r[idx]:.3f} | {ru_f1_cls[idx]:.3f} |"
                for idx, cls_name in enumerate(SENTIMENT_CLASSES)
            ],
            "",
            "### Roman Urdu Confusion Matrix (Rows = True, Columns = Predicted)",
            "",
            "| True \\ Predicted | negative | neutral | positive |",
            "| :--- | ---: | ---: | ---: |",
            *[
                f"| **{cls_name}** | {int(ru_cm[idx, 0])} | {int(ru_cm[idx, 1])} | {int(ru_cm[idx, 2])} |"
                for idx, cls_name in enumerate(SENTIMENT_CLASSES)
            ],
        ]
    else:
        roman_section = [
            "*Skipped: `data/roman_urdu_placeholder.csv` has 0 labeled rows. Add reviews (`review,true_sentiment`) and re-run `tests/run_browser_eval.py` to evaluate Roman Urdu in the browser.*"
        ]

    # Dynamic label provenance from data/labels_review.csv
    prov_counts = "reviewed and corrected by the author"
    rl_path = Path("data/labels_review.csv")
    if rl_path.exists():
        rl_df = pd.read_csv(rl_path).fillna("")
        n_rev = int((rl_df["reviewed"].astype(str).str.strip().str.lower() == "yes").sum())
        n_chg = int((rl_df["changed"].astype(str).str.strip().str.lower() == "yes").sum())
        prov_counts = f"reviewed and corrected by the author (`{n_rev} / {len(rl_df)}` reviewed, `{n_chg}` changed)"

    # Render results/eval_browser.md
    lines: list[str] = [
        "# Deployed Browser Pipeline Evaluation & Parity Report",
        "",
        "Evaluates the **actual deployed browser app** (`space/index.html` + `space/worker.js` via headless Chrome) running quantized ONNX weights through `@huggingface/transformers@4.3.2`.",
        "",
        f"- **Sentiment model (ONNX `q8`):** `Xenova/distilbert-base-uncased-finetuned-sst-2-english` (`max_prob < {DISTILBERT_NEUTRAL_THRESHOLD} -> neutral`, 256-token head+tail truncation)",
        f"- **Theme model (ONNX `q8`):** `Xenova/all-MiniLM-L6-v2` (`{METHOD}`, std `>= {SENTENCE_SIMILARITY_THRESHOLD}`, delivery hybrid `>= {DELIVERY_HYBRID_THRESHOLD}`, wait-time masked)",
        f"- **Browser download & speed (local Chrome):** one-time download `{meta['worker_downloaded_mb']:.2f} MB` (`firstLoad = {meta['first_load_sec']:.1f}s`); `to_label.csv` (60 rows): `{meta['to_label_60']['inferSec']:.2f}s` (`{meta['to_label_60']['secPer100']:.2f}s / 100`); `demo_150.csv` (150 rows): `{meta['demo_150']['inferSec']:.2f}s` (`{meta['demo_150']['secPer100']:.2f}s / 100`).",
        f"- **Label provenance & leakage note:** Evaluation labels in `data/to_label.csv` were first drafted by an AI assistant, then {prov_counts}. **No threshold was tuned on these labels.**",
        "",
        "---",
        "",
        "## 1. Browser Sentiment Evaluation (`data/to_label.csv`, `N = 60`)",
        "",
        f"- **Accuracy:** **{sent_acc:.3f}** ({int(round(sent_acc * 60))}/60)",
        f"- **Macro-F1:** **{sent_macro_f1:.3f}**",
        "",
        "### Per-Class Precision, Recall & F1",
        "",
        "| Class | Support | Precision | Recall | F1 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for idx, cls_name in enumerate(SENTIMENT_CLASSES):
        lines.append(
            f"| {cls_name} | {int(sup_cls[idx])} | {p_cls[idx]:.3f} | {r_cls[idx]:.3f} | {f1_cls[idx]:.3f} |"
        )

    lines.extend(
        [
            "",
            "### Confusion Matrix (Rows = True, Columns = Predicted)",
            "",
            "| True \\ Predicted | negative | neutral | positive |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    for idx, cls_name in enumerate(SENTIMENT_CLASSES):
        lines.append(f"| **{cls_name}** | {cm[idx, 0]} | {cm[idx, 1]} | {cm[idx, 2]} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Browser Theme Evaluation (Multi-Label, `N = 60`)",
            "",
            f"- **Micro Precision / Recall / F1:** `{theme_summary['micro_p']:.3f}` / `{theme_summary['micro_r']:.3f}` / **{theme_summary['micro_f1']:.3f}**",
            f"- **Macro-F1 (themes with support >= {MIN_RELIABLE_SUPPORT}, {theme_summary['reliable_count']}/7 themes):** **{theme_summary['macro_f1_reliable']:.3f}**",
            "",
            "| Theme | Support | Predicted | Precision | Recall | F1 | Reliability |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for row in theme_rows:
        lines.append(
            f"| {row['theme']} | {row['support']} | {row['predicted']} | "
            f"{row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} | {row['note']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Python Reference vs. Browser ONNX Parity",
            "",
            f"- **Sentiment agreement on `data/to_label.csv` (60):** **{par_tl['sent_matches']} / {par_tl['n']} ({par_tl['sent_agree_pct']:.2f}%)**",
            f"- **Sentiment agreement on `data/demo_150.csv` (150):** **{par_demo['sent_matches']} / {par_demo['n']} ({par_demo['sent_agree_pct']:.2f}%)**",
            f"- **Combined sentiment agreement (210 reviews):** **{combined_sent_matches} / {combined_n} ({combined_sent_pct:.2f}%)**",
            "",
            "### Per-Theme Agreement (Python FP32 vs. Browser ONNX `q8`)",
            "",
            "| Theme | `to_label.csv` (60) Agreement | `demo_150.csv` (150) Agreement | Combined (210) Agreement |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    for t in THEME_NAMES:
        a1, n1, p1 = par_tl["per_theme_agree"][t]
        a2, n2, p2 = par_demo["per_theme_agree"][t]
        ac = a1 + a2
        nc = n1 + n2
        lines.append(f"| {t} | {a1}/{n1} ({p1:.1f}%) | {a2}/{n2} ({p2:.1f}%) | {ac}/{nc} ({ac/nc*100:.1f}%) |")

    # Differing reviews tables
    for par in (par_tl, par_demo):
        sent_diffs = [d for d in par["diffs"] if d["sent_diff"]]
        theme_diffs = [d for d in par["diffs"] if not d["sent_diff"]]
        lines.extend(
            [
                "",
                f"### Differing Reviews on `{par['label']}` ({len(sent_diffs)} sentiment diffs, {len(theme_diffs)} theme-only diffs)",
                "",
            ]
        )
        if not par["diffs"]:
            lines.append("Zero differences between Python and Browser outputs.")
        else:
            lines.extend(
                [
                    "| ID | Diff Type | Python Sentiment | Browser Sentiment | Python Themes | Browser Themes | Review Preview |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
                ]
            )
            for d in par["diffs"]:
                dtype = "sentiment+theme" if (d["sent_diff"] and d["py_themes"] != d["br_themes"]) else ("sentiment" if d["sent_diff"] else "theme")
                prev = d["preview"].replace("|", "\\|")
                lines.append(
                    f"| {d['id']} | {dtype} | {d['py_sent']} | {d['br_sent']} | {d['py_themes']} | {d['br_themes']} | {prev} |"
                )

    lines.extend(["", "---", "", "## 4. Roman Urdu / Mixed-Language Browser Evaluation", "", *roman_section, ""])

    EVAL_BROWSER_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved {EVAL_BROWSER_MD}", flush=True)
    print(f"Browser sentiment Accuracy={sent_acc:.3f}, Macro-F1={sent_macro_f1:.3f}", flush=True)
    print(f"Browser themes Micro-F1={theme_summary['micro_f1']:.3f}, Macro-F1(sup>=5)={theme_summary['macro_f1_reliable']:.3f}", flush=True)
    print(
        f"Parity sentiment: to_label={par_tl['sent_agree_pct']:.2f}%, demo_150={par_demo['sent_agree_pct']:.2f}%, "
        f"combined={combined_sent_pct:.2f}% ({combined_sent_matches}/{combined_n})",
        flush=True,
    )


def run_roman_browser_phase(port: int = 8766) -> None:
    """Run only data/roman_urdu_placeholder.csv through space/index.html and merge into browser_run_meta.json."""
    from playwright.sync_api import sync_playwright

    with ROMAN_URDU_PATH.open("r", encoding="utf-8", newline="") as fh:
        ru_raw = list(csv.DictReader(fh))
    if not ru_raw:
        raise RuntimeError(f"{ROMAN_URDU_PATH} has 0 rows.")

    meta = json.loads(BROWSER_META_PATH.read_text(encoding="utf-8")) if BROWSER_META_PATH.exists() else {}
    server, _ = start_static_server(SPACE_DIR, port)
    url = f"http://127.0.0.1:{port}/"
    console_errors: list[str] = []
    page_errors: list[str] = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            context = browser.new_context(viewport={"width": 1366, "height": 900})
            page = context.new_page()
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(url, wait_until="networkidle", timeout=60_000)
            page.locator("#csv-input").set_input_files(str(ROMAN_URDU_PATH.resolve()))
            page.locator("#analyze-btn").click()
            page.wait_for_function(
                f"() => window.__FEEDBACK_RADAR_LAST_RUN__?.rows === {len(ru_raw)} && document.getElementById('progress-panel').classList.contains('hidden')",
                timeout=360_000,
            )
            page.wait_for_timeout(500)
            roman_metrics = page.evaluate("() => window.__FEEDBACK_RADAR_LAST_RUN__")
            roman_rows = page.evaluate("() => window.__FEEDBACK_RADAR_LAST_ROWS__")
            save_rows_csv(BROWSER_OUT_ROMAN, roman_rows)
            browser.close()

        meta["roman_urdu"] = roman_metrics
        BROWSER_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(
            f"[Browser Roman Urdu] {len(roman_rows)} rows done: infer={roman_metrics['inferSec']:.2f}s "
            f"({roman_metrics['secPer100']:.2f}s/100), notices={roman_metrics.get('notices')}, "
            f"console_errors={len(console_errors)}, page_errors={len(page_errors)}",
            flush=True,
        )
    finally:
        server.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate deployed browser app in space/ via Playwright + Python parity.")
    parser.add_argument("--phase", choices=["all", "browser", "roman-browser", "parity-eval"], default="all")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()

    if args.phase in ("all", "browser"):
        run_browser_phase(port=args.port)
    if args.phase == "roman-browser":
        run_roman_browser_phase(port=args.port)
    if args.phase in ("all", "parity-eval"):
        run_parity_and_eval_phase()


if __name__ == "__main__":
    main()

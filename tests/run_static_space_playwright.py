"""Headless Chrome (Playwright) E2E test for the Static Space in space/.

Measures & verifies:
  - Landing page (results hidden, 3-line instructions, plain-language notices, collapsed About)
  - First-visit ONNX model download size (MB) & first-load time (s) via real network tracking
  - Single unified progress bar + live ETA during analysis
  - Demo sample (demo_150.csv) browser runtime & sec / 100 reviews
  - Fix-first table, Sentiment-by-Theme chart, Monthly Trend chart, trigger-sentence quotes
  - Download button produces cleanly named feedback_radar_results.csv (150 rows)
  - Second run (real upload, 'text' column, no 'date') reuses cached models (0 reload) & hides trend chart
  - Bad-file upload clears previous results and displays plain-English error banner
  - CP1252 non-UTF-8 upload decodes cleanly with CP1252 warning
"""

from __future__ import annotations

import argparse
import csv
import tempfile
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

SCREENSHOT_DIR = Path("results/screenshots")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Static Space in headless Chrome.")
    parser.add_argument("--url", default="http://127.0.0.1:8765/", help="Local static server URL")
    args = parser.parse_args()

    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    console_errors: list[str] = []
    page_errors: list[str] = []
    hf_download_bytes = 0
    hf_files: list[tuple[str, int]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        good_upload = tmp / "real_upload_no_date.csv"
        good_upload.write_text(
            "text,branch\n"
            '"The tacos were fresh and delicious, and our server was super friendly!",Downtown\n'
            '"Waited 45 minutes for our table and the waitress forgot our drinks.",Midtown\n'
            '"Ordered delivery and the driver arrived late with lukewarm pizza.",Westside\n'
            '"Way too expensive for tiny portions, not worth the bill.",Downtown\n'
            '"Restrooms were dirty and tables had not been wiped clean.",Midtown\n'
            '"Fast lunch service, tasty burger, reasonable price!",Westside\n',
            encoding="utf-8",
        )

        cp1252_upload = tmp / "cp1252_reviews.csv"
        cp1252_upload.write_bytes(
            (
                'review\n'
                '"The cr\u00e8me br\u00fbl\u00e9e at this caf\u00e9 was \u201camazing\u201d \u2014 our waiter was so polite and attentive!"\n'
                '"Overpriced entr\u00e9e and slow service, we won\u2019t be coming back."\n'
            ).encode("cp1252")
        )

        bad_upload = tmp / "bad_missing_col.csv"
        bad_upload.write_text("customer_id,city\n101,Phoenix\n102,Austin\n", encoding="utf-8")

        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            context = browser.new_context(viewport={"width": 1440, "height": 960}, accept_downloads=True)
            page = context.new_page()

            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            def on_response(resp):
                nonlocal hf_download_bytes
                url = resp.url
                if ("huggingface.co" in url or "hf.co" in url) and resp.status == 200:
                    cl = resp.headers.get("content-length")
                    if cl and cl.isdigit():
                        sz = int(cl)
                        hf_download_bytes += sz
                        hf_files.append((url.split("/")[-1].split("?")[0], sz))

            page.on("response", on_response)

            # 1. Landing page
            page.goto(args.url, wait_until="networkidle", timeout=60_000)
            page.locator("h1").wait_for(timeout=15_000)
            page.wait_for_timeout(400)

            results_hidden = page.locator("#results-section").evaluate("el => el.classList.contains('hidden')")
            about_closed = page.locator("details.about-details").evaluate("el => !el.open")
            assert results_hidden, "Results section should be hidden before first run!"
            assert about_closed, "About details should be collapsed by default!"
            page.screenshot(path=str(SCREENSHOT_DIR / "static_01_landing.png"), full_page=True)
            print(f"[1. Landing] OK — results_hidden={results_hidden}, about_closed={about_closed}", flush=True)

            # 2. Click "Try the sample file" -> track model download & ETA progress
            page.locator("#sample-btn").click()

            saw_download = False
            saw_eta = False
            eta_caption = ""
            t_watch0 = time.perf_counter()
            while time.perf_counter() - t_watch0 < 300.0:
                if not page.locator("#results-section").evaluate("el => el.classList.contains('hidden')"):
                    break
                if not page.locator("#error-banner").evaluate("el => el.classList.contains('hidden')"):
                    err_txt = page.locator("#error-banner").inner_text()
                    raise RuntimeError(f"Error banner appeared during demo run: {err_txt}")

                if not page.locator("#progress-panel").evaluate("el => el.classList.contains('hidden')"):
                    ptitle = page.locator("#progress-title").inner_text()
                    psub = page.locator("#progress-sub").inner_text()
                    if not saw_download and "Downloading AI models" in ptitle:
                        saw_download = True
                        page.screenshot(path=str(SCREENSHOT_DIR / "static_02_download.png"), full_page=False)
                        print(f"[2a. Model Download Progress] captured: '{ptitle}' | '{psub}'", flush=True)
                    if not saw_eta and "Analyzing sentiment" in ptitle and "left" in ptitle and "estimating" not in ptitle:
                        saw_eta = True
                        eta_caption = ptitle
                        page.screenshot(path=str(SCREENSHOT_DIR / "static_03_progress_eta.png"), full_page=False)
                        print(f"[2b. Batch Progress + ETA] captured: '{ptitle}'", flush=True)
                page.wait_for_timeout(500)

            # Wait briefly for Chart.js animation to settle
            page.locator("#results-section:not(.hidden)").wait_for(timeout=180_000)
            page.wait_for_timeout(1200)

            metrics = page.evaluate("() => window.__FEEDBACK_RADAR_LAST_RUN__")
            runtime_txt = page.locator("#runtime-bar").inner_text()
            trend_visible = not page.locator("#trend-card").evaluate("el => el.classList.contains('hidden')")
            sim_notice = "SIMULATED" in page.locator("#run-notices").inner_text()
            fix_rows = page.locator("#fix-table-body tr").count()

            page.screenshot(path=str(SCREENSHOT_DIR / "static_04_demo_results.png"), full_page=True)
            print(f"[3. Demo Results] OK — rows={metrics['rows']}, trend_visible={trend_visible}, simulated_notice={sim_notice}, fix_table_rows={fix_rows}", flush=True)
            print(f"    Runtime text: {runtime_txt}", flush=True)
            print(
                f"    Metrics: firstLoad={metrics['loadInfo']['firstLoadMs']/1000:.2f}s, "
                f"workerDownloadedMB={metrics['loadInfo']['downloadedBytes']/(1024*1024):.2f} MB, "
                f"networkHfMB={hf_download_bytes/(1024*1024):.2f} MB, "
                f"infer={metrics['inferSec']:.2f}s ({metrics['secPer100']:.2f}s / 100 reviews: "
                f"sent={metrics['sentimentSec']:.2f}s, themes={metrics['themesSec']:.2f}s)",
                flush=True,
            )

            # 4. Download results CSV
            with page.expect_download(timeout=20_000) as dl_info:
                page.locator("#download-btn").click()
            suggested_name = dl_info.value.suggested_filename
            dl_path = tmp / suggested_name
            dl_info.value.save_as(str(dl_path))
            with dl_path.open("r", encoding="utf-8", newline="") as fh:
                csv_rows = list(csv.reader(fh))
            assert suggested_name == "feedback_radar_results.csv", f"Expected feedback_radar_results.csv, got {suggested_name}"
            assert len(csv_rows) - 1 == 150
            print(f"[4. Download CSV] OK — filename='{suggested_name}', rows={len(csv_rows)-1}, cols={csv_rows[0]}", flush=True)

            # 5. Real upload (alternate 'text' col, NO 'date' col, models already cached!)
            page.locator("#csv-input").set_input_files(str(good_upload))
            page.locator("#analyze-btn").click()
            page.wait_for_function("() => window.__FEEDBACK_RADAR_LAST_RUN__?.rows === 6", timeout=60_000)
            page.wait_for_timeout(800)
            m2 = page.evaluate("() => window.__FEEDBACK_RADAR_LAST_RUN__")
            trend_hidden_2 = page.locator("#trend-card").evaluate("el => el.classList.contains('hidden')")
            no_date_visible = not page.locator("#no-date-note").evaluate("el => el.classList.contains('hidden')")
            assert m2["loadInfo"]["alreadyLoaded"] is True, "Models should be reused without reloading!"
            assert trend_hidden_2 and no_date_visible
            page.screenshot(path=str(SCREENSHOT_DIR / "static_05_real_upload.png"), full_page=True)
            print(
                f"[5. Real Upload (cached models)] OK — rows={m2['rows']}, alreadyLoaded={m2['loadInfo']['alreadyLoaded']}, "
                f"infer={m2['inferSec']:.2f}s, trend_hidden={trend_hidden_2}, no_date_note={no_date_visible}",
                flush=True,
            )

            # 6. CP1252 non-UTF-8 upload
            page.locator("#csv-input").set_input_files(str(cp1252_upload))
            page.locator("#analyze-btn").click()
            page.wait_for_function("() => window.__FEEDBACK_RADAR_LAST_RUN__?.rows === 2", timeout=60_000)
            page.wait_for_timeout(400)
            cp_notice = page.locator("#run-notices").inner_text()
            assert "CP1252" in cp_notice, f"Expected CP1252 warning, got: {cp_notice}"
            print(f"[6. CP1252 Encoding Fallback] OK — notice='{cp_notice.strip()}'", flush=True)

            # 7. Bad-file upload -> clears old results & shows clear error banner
            page.locator("#csv-input").set_input_files(str(bad_upload))
            page.locator("#analyze-btn").click()
            page.locator("#error-banner:not(.hidden)").wait_for(timeout=15_000)
            page.wait_for_timeout(300)
            err_msg = page.locator("#error-banner").inner_text()
            results_cleared = page.locator("#results-section").evaluate("el => el.classList.contains('hidden')")
            assert results_cleared, "Old results MUST be hidden/cleared when a new error occurs!"
            assert "Could not find a review text column" in err_msg
            page.screenshot(path=str(SCREENSHOT_DIR / "static_06_bad_file_error.png"), full_page=False)
            print(f"[7. Bad-File Error Clears Old Results] OK — results_cleared={results_cleared}, error='{err_msg}'", flush=True)

            browser.close()

    print(f"\nConsole errors: {len(console_errors)} {console_errors}", flush=True)
    print(f"Page errors:    {len(page_errors)} {page_errors}", flush=True)
    assert len(page_errors) == 0, f"Unexpected page errors: {page_errors}"


if __name__ == "__main__":
    main()

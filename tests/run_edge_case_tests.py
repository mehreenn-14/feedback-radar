"""Run the 8 required edge-case tests and save results + actual messages to results/edge_case_tests.md."""

from __future__ import annotations

import time
from pathlib import Path

from pipeline import (
    DEFAULT_MAX_ROWS,
    DEFAULT_SENTIMENT_MODEL,
    MAX_TOKEN_LENGTH,
    METHOD,
    build_summary,
    clear_sentence_cache,
    load_and_validate_csv,
    load_sentiment_model,
    load_theme_model,
    predict_sentiment,
    predict_themes,
)
from pipeline.sentiment import encode_head_tail_batch
from pipeline.validate import ValidationError

OUT_PATH = Path("results/edge_case_tests.md")


def run_full_pipeline_timed(val) -> tuple[float, str]:
    df = val.df.copy()
    texts = df["review"].tolist()
    t0 = time.perf_counter()
    sent = predict_sentiment(
        texts,
        model_name=DEFAULT_SENTIMENT_MODEL,
        max_length=MAX_TOKEN_LENGTH,
        head_tail=True,
    )
    clear_sentence_cache()
    themes_lists, _ = predict_themes(texts, method=METHOD, use_cache=False)
    df["sentiment"] = sent["sentiment"]
    df["neg_score"] = sent["neg_score"]
    df["themes_list"] = themes_lists
    summary = build_summary(df)
    dt = time.perf_counter() - t0
    return dt, f"rows={len(df)}, sentiments={df['sentiment'].value_counts().to_dict()}, top_theme={summary.fix_first_df.iloc[0]['Theme']}"


def main() -> None:
    print("Preloading models once for edge-case test suite...", flush=True)
    tok, _ = load_sentiment_model(DEFAULT_SENTIMENT_MODEL)
    load_theme_model()

    results: list[dict] = []

    # 1. Empty CSV (0 bytes)
    t0 = time.perf_counter()
    try:
        load_and_validate_csv(b"")
        status, msg = "FAIL (expected error)", "No error raised"
    except ValidationError as exc:
        status, msg = "PASS (rejected cleanly)", str(exc)
    results.append({"case": "1. Empty CSV (0 bytes)", "status": status, "time": f"{time.perf_counter()-t0:.3f}s", "message": msg})

    # 2. Header-only CSV
    t0 = time.perf_counter()
    try:
        load_and_validate_csv(b"review,date,branch\n")
        status, msg = "FAIL (expected error)", "No error raised"
    except ValidationError as exc:
        status, msg = "PASS (rejected cleanly)", str(exc)
    results.append({"case": "2. Header-only CSV (0 rows)", "status": status, "time": f"{time.perf_counter()-t0:.3f}s", "message": msg})

    # 3. Missing review column
    t0 = time.perf_counter()
    try:
        load_and_validate_csv(b"customer_id,city,rating\n101,Phoenix,5\n102,Austin,2\n")
        status, msg = "FAIL (expected error)", "No error raised"
    except ValidationError as exc:
        status, msg = "PASS (rejected cleanly)", str(exc)
    results.append({"case": "3. Missing review column", "status": status, "time": f"{time.perf_counter()-t0:.3f}s", "message": msg})

    # 4. Alternate accepted column name ("text")
    t0 = time.perf_counter()
    val4 = load_and_validate_csv(
        b'text,date\n"Delicious tacos and super friendly waiter!",2025-05-01\n"Wait time was awful and food arrived cold.",2025-05-02\n'
    )
    dt4, detail4 = run_full_pipeline_timed(val4)
    results.append(
        {
            "case": '4. Accepted alternate column name ("text")',
            "status": "PASS",
            "time": f"{dt4:.2f}s",
            "message": f"Accepted 'text' -> normalized to 'review' (has_date={val4.has_date}); {detail4}",
        }
    )

    # 5. Non-UTF-8 file (Windows-1252 bytes: accented chars + smart quotes)
    cp1252_text = (
        'review\n'
        '"The cr\u00e8me br\u00fbl\u00e9e at this caf\u00e9 was \u201camazing\u201d \u2014 waiter was polite!"\n'
        '"Overpriced entr\u00e9e, won\u2019t return."\n'
    )
    cp1252_bytes = cp1252_text.encode("cp1252")
    val5 = load_and_validate_csv(cp1252_bytes)
    dt5, detail5 = run_full_pipeline_timed(val5)
    results.append(
        {
            "case": "5. Non-UTF-8 file (CP1252 encoding)",
            "status": "PASS",
            "time": f"{dt5:.2f}s",
            "message": f"Warnings: {val5.warnings} | {detail5}",
        }
    )

    # 6. A 500-word review (confirm head+tail 256-token truncation)
    long_500 = (
        "START_OPENING We arrived early for dinner and the restaurant looked lovely. "
        + ("The menu had many pasta, salad, pizza, and soup options for our group of four. " * 32)
        + "Unfortunately we waited over an hour, the server forgot our fries, and the bill was overpriced. END_VERDICT"
    )
    assert len(long_500.split()) >= 500
    enc_check = encode_head_tail_batch(tok, [long_500], max_length=MAX_TOKEN_LENGTH, head_tail=True)
    decoded_check = tok.decode(enc_check["input_ids"][0], skip_special_tokens=True)
    assert enc_check["input_ids"].shape[1] == MAX_TOKEN_LENGTH
    assert "START_OPENING" in decoded_check and "END_VERDICT" in decoded_check
    csv_500 = f'review\n"{long_500}"\n'.encode("utf-8")
    val6 = load_and_validate_csv(csv_500)
    dt6, detail6 = run_full_pipeline_timed(val6)
    results.append(
        {
            "case": f"6. Long review ({len(long_500.split())} words)",
            "status": "PASS",
            "time": f"{dt6:.2f}s",
            "message": f"Truncated cleanly to {MAX_TOKEN_LENGTH} tokens (start+end preserved). Warnings: {val6.warnings} | {detail6}",
        }
    )

    # 7. 5,000-row file (data/stress_5000.csv) — confirm DEFAULT_MAX_ROWS=500 cap message & runtime
    print("Running test 7: 5,000-row file (capped to 500 rows)...", flush=True)
    val7 = load_and_validate_csv("data/stress_5000.csv")
    assert len(val7.df) == DEFAULT_MAX_ROWS and val7.was_sampled
    dt7, detail7 = run_full_pipeline_timed(val7)
    results.append(
        {
            "case": "7. 5,000-row file (data/stress_5000.csv, default 500-row cap)",
            "status": "PASS",
            "time": f"{dt7:.2f}s ({dt7 / 5.0:.2f}s / 100)",
            "message": f"Warnings: {val7.warnings} | {detail7}",
        }
    )

    # 8. File with blank rows and duplicate rows
    dup_csv = (
        'review\n'
        '"Great burger and fries, friendly server!"\n'
        '""\n'
        '"   "\n'
        '"Great burger and fries, friendly server!"\n'
        '"Delivery was late and the pizza arrived cold."\n'
        '\n'
        '"Delivery was late and the pizza arrived cold."\n'
    ).encode("utf-8")
    val8 = load_and_validate_csv(dup_csv)
    dt8, detail8 = run_full_pipeline_timed(val8)
    results.append(
        {
            "case": "8. Blank rows & duplicate rows",
            "status": "PASS",
            "time": f"{dt8:.2f}s",
            "message": (
                f"original_rows={val8.original_row_count}, blank_dropped={val8.blank_rows_dropped}, "
                f"kept_including_duplicates={len(val8.df)}. Warnings: {val8.warnings} | {detail8}"
            ),
        }
    )

    # Write Markdown report
    lines = [
        "# Edge-Case & Scale Test Results",
        "",
        f"Measured on **local CPU** (`{DEFAULT_SENTIMENT_MODEL}`, 256-token head+tail truncation; "
        f"`{METHOD}` theme tagging; `DEFAULT_MAX_ROWS = {DEFAULT_MAX_ROWS}`).",
        "",
        "| Test Case | Status | Time (Local CPU) | Actual Message / Observed Behavior |",
        "| :--- | :--- | ---: | :--- |",
    ]
    for r in results:
        safe_msg = r["message"].replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {r['case']} | **{r['status']}** | {r['time']} | {safe_msg} |")

    lines.append("")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved edge-case test results to {OUT_PATH}", flush=True)
    for r in results:
        print(f"[{r['status']}] {r['case']} ({r['time']}) -> {r['message']}", flush=True)


if __name__ == "__main__":
    main()

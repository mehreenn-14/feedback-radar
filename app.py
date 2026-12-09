"""Feedback Radar — Gradio web app for restaurant owners (free CPU only).

Models are loaded ONCE at startup so every Analyze click reuses cached CPU weights.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import gradio as gr
import pandas as pd

from pipeline import (
    DEFAULT_MAX_ROWS,
    DEFAULT_SENTIMENT_MODEL,
    MAX_TOKEN_LENGTH,
    METHOD,
    THEME_MODEL_NAME,
    build_summary,
    create_monthly_trend_chart,
    create_theme_sentiment_chart,
    get_default_threshold,
    load_and_validate_csv,
    load_sentiment_model,
    load_theme_model,
    predict_sentiment,
    predict_themes,
)
from pipeline.validate import ValidationError

SAMPLE_CSV_PATH = Path("data/demo_150.csv")

# Load both CPU models ONCE at startup (never per click)
print("Preloading sentiment and theme models on CPU at startup...")
_startup_t0 = time.perf_counter()
load_sentiment_model(DEFAULT_SENTIMENT_MODEL)
load_theme_model()
_startup_elapsed = time.perf_counter() - _startup_t0
print(f"Models loaded on CPU in {_startup_elapsed:.1f}s.")


def run_analysis(
    file_obj: str | None,
    is_sample: bool = False,
    max_rows: int | None = DEFAULT_MAX_ROWS,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
):
    """Run the 4-stage pipeline on an uploaded CSV (or demo sample).

    Pass `max_rows=None` for full-file processing (used by compare.py and evaluate.py).
    """
    if not file_obj:
        raise gr.Error("Please upload a CSV file first, or click 'Try the sample file'.")

    t_total_start = time.perf_counter()
    progress(0.02, desc="Validating CSV file...")

    try:
        val = load_and_validate_csv(file_obj, max_rows=max_rows)
    except ValidationError as exc:
        raise gr.Error(str(exc)) from exc

    df = val.df.copy()
    texts = df["review"].tolist()
    n_reviews = len(texts)

    # Stage 2: Sentiment (10% -> 65%)
    t_sent_start = time.perf_counter()

    def _sent_progress(frac: float, desc: str) -> None:
        progress(0.05 + 0.60 * frac, desc=desc)

    sent_out = predict_sentiment(
        texts,
        model_name=DEFAULT_SENTIMENT_MODEL,
        progress_cb=_sent_progress,
    )
    t_sent = time.perf_counter() - t_sent_start

    # Stage 3: Themes (65% -> 92%)
    t_theme_start = time.perf_counter()

    def _theme_progress(frac: float, desc: str) -> None:
        progress(0.65 + 0.27 * frac, desc=desc)

    themes_lists, _ = predict_themes(
        texts,
        method=METHOD,
        progress_cb=_theme_progress,
    )
    t_theme = time.perf_counter() - t_theme_start

    # Stage 4: Summary & charts (92% -> 100%)
    progress(0.94, desc="Building Fix-First summary and charts...")
    t_sum_start = time.perf_counter()

    df["sentiment"] = sent_out["sentiment"]
    df["sentiment_confidence"] = sent_out["confidence"]
    df["neg_score"] = sent_out["neg_score"]
    df["pos_score"] = sent_out["pos_score"]
    df["themes_list"] = themes_lists
    df["themes"] = [", ".join(t) if t else "other / general" for t in themes_lists]

    summary = build_summary(df)
    theme_fig = create_theme_sentiment_chart(summary.fix_first_df)
    trend_fig = create_monthly_trend_chart(df, is_simulated_demo=is_sample)

    # Write full per-review results CSV for download
    export_cols = [c for c in ["review", "sentiment", "sentiment_confidence", "themes", "date", "branch", "rating"] if c in df.columns]
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix="_feedback_radar_results.csv")
    tmp.close()
    df[export_cols].to_csv(tmp.name, index=False, encoding="utf-8")

    t_sum = time.perf_counter() - t_sum_start
    t_total = time.perf_counter() - t_total_start
    sec_per_100 = (t_total / max(1, n_reviews)) * 100.0

    # Compose notices / warnings banner
    notice_lines: list[str] = []
    if val.was_sampled:
        notice_lines.append(
            f"**Sample Notice:** Analysed a random sample of **{n_reviews:,} of {val.total_valid_rows:,} reviews** "
            f"(per-run row cap: {max_rows:,} for fast free-CPU turnaround)."
        )
    if is_sample:
        notice_lines.append(
            "**Demo Sample Notice:** `data/demo_150.csv` contains 150 restaurant reviews sampled from "
            "`data/reviews_sample.csv` so the demo finishes quickly on free CPU. Its `date` and `branch` "
            "columns are **SIMULATED** for demonstration; review texts come from Yelp's public dataset "
            "(used for non-commercial, educational purposes)."
        )
    for w in val.warnings:
        if val.was_sampled and w.startswith("Analysed a random sample"):
            continue
        notice_lines.append(f"- {w}")
    notices_md = "\n\n".join(notice_lines) if notice_lines else ""

    # Small live timing line so performance can be re-measured on live HF Space CPU
    timing_md = (
        f"**Runtime on this CPU:** Processed **{n_reviews:,} reviews** in **{t_total:.2f}s** "
        f"(**{sec_per_100:.2f}s per 100 reviews**, max {MAX_TOKEN_LENGTH} tokens head+tail — "
        f"sentiment: {t_sent:.2f}s, themes: {t_theme:.2f}s, summary/charts: {t_sum:.2f}s)."
    )

    progress(1.0, desc="Done!")

    trend_update = (
        gr.update(value=trend_fig, visible=True)
        if trend_fig is not None
        else gr.update(value=None, visible=False)
    )
    trend_note = (
        ""
        if trend_fig is not None
        else "*No valid `date` column was found in this CSV, so the monthly trend chart is hidden.*"
    )

    return (
        notices_md,
        timing_md,
        summary.plain_english_summary,
        summary.fix_first_df,
        theme_fig,
        trend_update,
        trend_note,
        summary.quotes_markdown,
        gr.update(value=tmp.name, visible=True),
    )


def analyze_uploaded(file_obj: str | None, progress: gr.Progress = gr.Progress(track_tqdm=False)):
    return run_analysis(file_obj, is_sample=False, progress=progress)


def analyze_sample(progress: gr.Progress = gr.Progress(track_tqdm=False)):
    if not SAMPLE_CSV_PATH.exists():
        raise gr.Error(
            "Demo sample file data/demo_150.csv is missing. Run build_data.py first."
        )
    return run_analysis(str(SAMPLE_CSV_PATH), is_sample=True, progress=progress)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Feedback Radar — Restaurant Review Analyzer") as demo:
        gr.Markdown(
            f"""
# Feedback Radar
Turn a CSV of customer reviews into clear sentiment, recurring themes, and a **What to Fix First** action plan.

1. **Upload** a CSV file containing a `review` (or `text` / `comment`) column — optional `date`, `rating`, and `branch` columns are detected automatically (files over {DEFAULT_MAX_ROWS:,} rows analyse a random sample of {DEFAULT_MAX_ROWS:,} for fast CPU turnaround).
2. **Click Analyze** (or click **Try the sample file** to test on 150 restaurant reviews with simulated dates and branches in about a minute).
3. **Review** the Fix-First table, charts, and customer quotes, then download the full per-review results CSV.

> **Language Notice:** These models (`cardiffnlp/twitter-roberta-base-sentiment-latest` and `all-MiniLM-L6-v2`) are tuned for **English**. Accuracy on **Urdu** and **Roman Urdu** reviews is lower. Files that look mostly non-English will trigger an automatic warning.
"""
        )

        with gr.Row():
            file_input = gr.File(
                label="Upload Restaurant Reviews CSV",
                file_types=[".csv"],
                type="filepath",
            )
        with gr.Row():
            analyze_btn = gr.Button("Analyze", variant="primary")
            sample_btn = gr.Button(
                "Try the sample file (150 reviews, ~1 min)",
                variant="secondary",
            )

        notices_out = gr.Markdown(value="")
        timing_out = gr.Markdown(value="")
        summary_out = gr.Markdown(label="Plain-English Summary")

        gr.Markdown(
            "**How the Fix-First table is ranked:** Themes are ordered by the **number of negative mentions** "
            "(equivalent to `% negative × mentions`, ties broken by `% negative`). Any theme with at least **5 mentions** "
            "and **more than 50% negative** is flagged as **Serious** (or **Serious (low volume)** when volume is small); "
            "themes with fewer than 5 mentions are marked **Too few to judge**."
        )
        fix_table_out = gr.Dataframe(
            label="What to Fix First (Ranked by Number of Negative Mentions)",
            interactive=False,
            wrap=True,
        )

        with gr.Row():
            theme_chart_out = gr.Plot(label="Sentiment by Theme")
            trend_chart_out = gr.Plot(label="Monthly Sentiment Trend", visible=False)

        trend_note_out = gr.Markdown(value="")
        quotes_out = gr.Markdown(value="")
        download_out = gr.File(label="Download Full Per-Review Results CSV", visible=False)

        gr.Markdown(
            f"""
---
*Runs on free CPU. Models loaded once at startup: `{DEFAULT_SENTIMENT_MODEL}` (CC BY 4.0) & `{THEME_MODEL_NAME}` (Apache 2.0). Theme method: `{METHOD}` (threshold `{get_default_threshold(METHOD)}`, fixed up front; not tuned on test labels).*
"""
        )

        outputs = [
            notices_out,
            timing_out,
            summary_out,
            fix_table_out,
            theme_chart_out,
            trend_chart_out,
            trend_note_out,
            quotes_out,
            download_out,
        ]

        analyze_btn.click(fn=analyze_uploaded, inputs=[file_input], outputs=outputs)
        sample_btn.click(fn=analyze_sample, inputs=[], outputs=outputs)

    return demo


demo = build_ui()

if __name__ == "__main__":
    demo.launch()

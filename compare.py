"""Compare sentiment models and theme-tagging methods on the hand-labeled data/to_label.csv.

Runs full-file evaluation (no row cap) on the same hand-labeled set and writes a
Markdown comparison report to results/model_comparison.md:

  1. Sentiment models:
     - distilbert-base-uncased-finetuned-sst-2-english (binary; max_prob < 0.75 -> neutral)
     - cardiffnlp/twitter-roberta-base-sentiment-latest (3-class)
     Metrics: Accuracy, Macro-F1, Seconds per 100 reviews (local CPU).

  2. Theme methods (all-MiniLM-L6-v2):
     - whole_review (threshold = 0.35)
     - sentence_level (threshold = 0.45)
     Metrics: Precision, Recall, F1, and labeled Support per theme (marking themes with
     < 5 labeled examples as "not reliably measured"), overall Micro/Macro-F1, and
     Seconds per 100 reviews (cold uncached local CPU).
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from pipeline.sentiment import (
    DISTILBERT_MODEL,
    DISTILBERT_NEUTRAL_THRESHOLD,
    MAX_TOKEN_LENGTH,
    ROBERTA_MODEL,
    load_sentiment_model,
    predict_sentiment,
)
from pipeline.themes import (
    DELIVERY_HYBRID_THRESHOLD,
    SENTENCE_SIMILARITY_THRESHOLD,
    THEME_NAMES,
    THEME_SIMILARITY_THRESHOLD,
    clear_sentence_cache,
    load_theme_model,
    predict_themes,
)

TO_LABEL_PATH = Path("data/to_label.csv")
RESULTS_DIR = Path("results")
OUT_MD_PATH = RESULTS_DIR / "model_comparison.md"

MIN_RELIABLE_SUPPORT = 5
SENTIMENT_CLASSES = ["negative", "neutral", "positive"]

# Flexible alias mapping so human labels like "food", "service", "takeout" parse cleanly
THEME_ALIASES: dict[str, str] = {
    "food": "food quality",
    "food quality": "food quality",
    "food_quality": "food quality",
    "delivery": "delivery",
    "delivery & takeout": "delivery",
    "delivery and takeout": "delivery",
    "takeout": "delivery",
    "take-out": "delivery",
    "price": "price",
    "price & value": "price",
    "price and value": "price",
    "value": "price",
    "cost": "price",
    "staff": "staff",
    "staff & service": "staff",
    "staff and service": "staff",
    "service": "staff",
    "cleanliness": "cleanliness",
    "clean": "cleanliness",
    "hygiene": "cleanliness",
    "order accuracy": "order accuracy",
    "order_accuracy": "order accuracy",
    "accuracy": "order accuracy",
    "wrong order": "order accuracy",
    "wait time": "wait time",
    "wait_time": "wait time",
    "wait": "wait time",
    "speed": "wait time",
}

SENTIMENT_ALIASES: dict[str, str] = {
    "neg": "negative",
    "negative": "negative",
    "-1": "negative",
    "neu": "neutral",
    "neutral": "neutral",
    "mixed": "neutral",
    "0": "neutral",
    "pos": "positive",
    "positive": "positive",
    "1": "positive",
}


def normalize_sentiment_label(raw: str) -> str:
    cleaned = str(raw).strip().lower()
    return SENTIMENT_ALIASES.get(cleaned, cleaned)


def parse_theme_labels(raw: str) -> set[str]:
    text = str(raw).strip().lower()
    if not text or text in ("none", "n/a", "na", "-", "other", "general"):
        return set()
    parts = [p.strip() for p in re.split(r"[,;|/]+", text) if p.strip()]
    out: set[str] = set()
    for part in parts:
        mapped = THEME_ALIASES.get(part)
        if mapped in THEME_NAMES:
            out.add(mapped)
    return out


def compare_sentiment_models(texts: list[str], y_true: list[str]) -> tuple[list[dict], str]:
    rows: list[dict] = []
    n = len(texts)

    configs = [
        (
            "DistilBERT SST-2 (binary -> 3-class)",
            DISTILBERT_MODEL,
            f"max_prob < {DISTILBERT_NEUTRAL_THRESHOLD} -> neutral",
        ),
        (
            "Twitter-RoBERTa (3-class)",
            ROBERTA_MODEL,
            "native 3-class",
        ),
    ]

    for display_name, model_name, mapping_note in configs:
        # Preload once outside inference timer
        load_sentiment_model(model_name)
        t0 = time.perf_counter()
        out = predict_sentiment(
            texts,
            model_name=model_name,
            neutral_threshold=DISTILBERT_NEUTRAL_THRESHOLD,
            max_length=MAX_TOKEN_LENGTH,
            head_tail=True,
        )
        elapsed = time.perf_counter() - t0
        y_pred = out["sentiment"]

        acc = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, labels=SENTIMENT_CLASSES, average="macro", zero_division=0)
        sec_per_100 = (elapsed / max(1, n)) * 100.0

        rows.append(
            {
                "Model": display_name,
                "HF ID": model_name,
                "Label Handling": mapping_note,
                "Accuracy": acc,
                "Macro-F1": macro_f1,
                "Sec / 100 (Local CPU)": sec_per_100,
                "Total Sec": elapsed,
            }
        )

    winner = max(rows, key=lambda r: (r["Macro-F1"], r["Accuracy"]))
    summary = (
        f"**Sentiment winner by the numbers:** `{winner['HF ID']}` "
        f"(Macro-F1 = **{winner['Macro-F1']:.3f}**, Accuracy = **{winner['Accuracy']:.3f}**, "
        f"**{winner['Sec / 100 (Local CPU)']:.2f}s / 100 reviews** on local CPU)."
    )
    return rows, summary


def compare_theme_methods(texts: list[str], true_sets: list[set[str]]) -> tuple[dict[str, dict], list[dict]]:
    load_theme_model()
    n = len(texts)

    method_configs = [
        ("whole_review", THEME_SIMILARITY_THRESHOLD),
        ("sentence_level", SENTENCE_SIMILARITY_THRESHOLD),
    ]

    overall_summary: dict[str, dict] = {}
    per_theme_rows: list[dict] = []

    preds_by_method: dict[str, list[set[str]]] = {}
    for method_name, thresh in method_configs:
        clear_sentence_cache()
        t0 = time.perf_counter()
        assigned, _ = predict_themes(
            texts,
            threshold=thresh,
            method=method_name,
            use_cache=False,
        )
        elapsed = time.perf_counter() - t0
        preds_by_method[method_name] = [set(lst) for lst in assigned]

        # Micro-F1 across all review x theme binary decisions
        y_true_flat = [1 if t in ts else 0 for ts in true_sets for t in THEME_NAMES]
        y_pred_flat = [1 if t in ps else 0 for ps in preds_by_method[method_name] for t in THEME_NAMES]
        micro_p, micro_r, micro_f1, _ = precision_recall_fscore_support(
            y_true_flat, y_pred_flat, average="binary", zero_division=0
        )
        overall_summary[method_name] = {
            "threshold": thresh,
            "micro_p": float(micro_p),
            "micro_r": float(micro_r),
            "micro_f1": float(micro_f1),
            "sec_per_100": (elapsed / max(1, n)) * 100.0,
            "total_sec": elapsed,
        }

    for theme in THEME_NAMES:
        y_t = [1 if theme in ts else 0 for ts in true_sets]
        support = int(sum(y_t))
        note = "not reliably measured" if support < MIN_RELIABLE_SUPPORT else ""
        row: dict = {"Theme": theme, "Support": support, "Note": note}
        for method_name, _ in method_configs:
            y_p = [1 if theme in ps else 0 for ps in preds_by_method[method_name]]
            p, r, f1, _ = precision_recall_fscore_support(y_t, y_p, average="binary", zero_division=0)
            row[f"{method_name}_P"] = float(p)
            row[f"{method_name}_R"] = float(r)
            row[f"{method_name}_F1"] = float(f1)
        per_theme_rows.append(row)

    # Compute macro-F1 over reliable themes (support >= 5) and all themes
    for method_name, _ in method_configs:
        reliable_f1s = [r[f"{method_name}_F1"] for r in per_theme_rows if r["Support"] >= MIN_RELIABLE_SUPPORT]
        all_f1s = [r[f"{method_name}_F1"] for r in per_theme_rows]
        overall_summary[method_name]["macro_f1_reliable"] = (
            sum(reliable_f1s) / len(reliable_f1s) if reliable_f1s else 0.0
        )
        overall_summary[method_name]["macro_f1_all"] = sum(all_f1s) / len(all_f1s) if all_f1s else 0.0

    return overall_summary, per_theme_rows


def render_markdown(
    n_sent: int,
    sent_rows: list[dict],
    sent_summary: str,
    n_theme: int,
    theme_overall: dict[str, dict],
    theme_rows: list[dict],
) -> str:
    lines: list[str] = [
        "# Model & Theme Method Comparison",
        "",
        f"Evaluated on hand-labeled `{TO_LABEL_PATH}` (full file, no row cap; local CPU timings, "
        f"256-token head+tail truncation for sentiment).",
        "",
        "## 1. Sentiment Model Comparison",
        "",
        f"Labeled sentiment rows evaluated: **{n_sent}**",
        "",
        "| Model | Label Handling | Accuracy | Macro-F1 | Sec / 100 Reviews (Local CPU) |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]
    for r in sent_rows:
        lines.append(
            f"| `{r['HF ID']}` | {r['Label Handling']} | {r['Accuracy']:.3f} | "
            f"{r['Macro-F1']:.3f} | {r['Sec / 100 (Local CPU)']:.2f}s |"
        )
    lines.extend(["", sent_summary, ""])

    lines.extend(
        [
            "## 2. Theme Method Comparison (`whole_review` vs. `sentence_level`)",
            "",
            f"Labeled theme rows evaluated: **{n_theme}** (cold uncached local CPU timings; "
            f"`sentence_level` uses threshold `{SENTENCE_SIMILARITY_THRESHOLD:.2f}` for standard themes, "
            f"hybrid keyword + `{DELIVERY_HYBRID_THRESHOLD:.2f}` for `delivery`, and wait-staff masking for `wait time`; "
            f"themes with support < {MIN_RELIABLE_SUPPORT} are marked *not reliably measured*).",
            "",
            "### Overall Theme Summary",
            "",
            "| Method | Threshold | Micro-P | Micro-R | Micro-F1 | Macro-F1 (support >= 5) | Sec / 100 Reviews (Local CPU) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for m_name in ("whole_review", "sentence_level"):
        s = theme_overall[m_name]
        th_label = (
            f"{s['threshold']:.2f} (delivery hybrid {DELIVERY_HYBRID_THRESHOLD:.2f})"
            if m_name == "sentence_level"
            else f"{s['threshold']:.2f}"
        )
        lines.append(
            f"| `{m_name}` | {th_label} | {s['micro_p']:.3f} | {s['micro_r']:.3f} | "
            f"{s['micro_f1']:.3f} | {s['macro_f1_reliable']:.3f} | {s['sec_per_100']:.2f}s |"
        )

    lines.extend(
        [
            "",
            "### Per-Theme Precision, Recall & F1 (with Support)",
            "",
            "| Theme | Support | whole_review P | whole_review R | whole_review F1 | sentence_level P | sentence_level R | sentence_level F1 | Note |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for r in theme_rows:
        lines.append(
            f"| {r['Theme']} | {r['Support']} | "
            f"{r['whole_review_P']:.3f} | {r['whole_review_R']:.3f} | {r['whole_review_F1']:.3f} | "
            f"{r['sentence_level_P']:.3f} | {r['sentence_level_R']:.3f} | {r['sentence_level_F1']:.3f} | "
            f"{r['Note']} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    if not TO_LABEL_PATH.exists():
        print(f"Error: {TO_LABEL_PATH} not found. Run build_data.py first.")
        sys.exit(1)

    df = pd.read_csv(TO_LABEL_PATH, keep_default_na=False)
    if "true_sentiment" not in df.columns or "true_themes" not in df.columns:
        print(f"Error: {TO_LABEL_PATH} must contain 'review', 'true_sentiment', and 'true_themes' columns.")
        sys.exit(1)

    sent_mask = df["true_sentiment"].astype(str).str.strip().ne("")
    if not sent_mask.any():
        print(
            f"{TO_LABEL_PATH} has no human labels yet (true_sentiment is empty). "
            "Please hand-label data/to_label.csv first, then re-run compare.py."
        )
        sys.exit(0)

    labeled_df = df[sent_mask].copy().reset_index(drop=True)
    texts = labeled_df["review"].astype(str).tolist()
    y_true_sent = [normalize_sentiment_label(v) for v in labeled_df["true_sentiment"].tolist()]

    invalid_sent = sorted(set(y_true_sent) - set(SENTIMENT_CLASSES))
    if invalid_sent:
        print(f"Error: unexpected true_sentiment values found: {invalid_sent}. Expected negative/neutral/positive.")
        sys.exit(1)

    true_theme_sets = [parse_theme_labels(v) for v in labeled_df["true_themes"].tolist()]

    print(f"Running sentiment comparison on {len(texts)} hand-labeled reviews...")
    sent_rows, sent_summary = compare_sentiment_models(texts, y_true_sent)

    print(f"Running theme comparison (whole_review vs sentence_level) on {len(texts)} hand-labeled reviews...")
    theme_overall, theme_rows = compare_theme_methods(texts, true_theme_sets)

    md = render_markdown(
        n_sent=len(texts),
        sent_rows=sent_rows,
        sent_summary=sent_summary,
        n_theme=len(texts),
        theme_overall=theme_overall,
        theme_rows=theme_rows,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_MD_PATH.write_text(md, encoding="utf-8")
    print(f"\nSaved comparison report to {OUT_MD_PATH}\n")
    print(md)


if __name__ == "__main__":
    main()

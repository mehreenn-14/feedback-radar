"""Evaluate the final Feedback Radar pipeline against human labels.

Reads the hand-labeled CSV (default: data/to_label.csv) with `max_rows=None`
(no row cap), runs the final pipeline (sentiment + themes), and writes a
detailed Markdown report to results/eval.md:

  1. Sentiment evaluation: accuracy, macro-F1, per-class precision/recall/F1,
     support, and 3x3 confusion matrix.
  2. Theme evaluation: per-theme support, precision, recall, F1, marking any
     theme with < 5 labeled examples as "not reliably measured", plus micro-F1
     and macro-F1 (over themes with support >= 5).
  3. Threshold sensitivity tables (SENSITIVITY ONLY — clearly stating that no
     threshold was tuned on these labels):
       - Theme similarity threshold: [0.35, 0.40, 0.45, 0.50, 0.55]
       - DistilBERT neutral threshold: [0.60, 0.65, 0.75, 0.85, 0.90]
  4. Optional Roman Urdu / mixed-language evaluation (data/roman_urdu_placeholder.csv)
     reported side-by-side next to the English sentiment result.
  5. Optional secondary star-rating agreement sanity check on data/reviews_sample.csv
     (explicitly stating that star ratings are NOT ground truth).
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from pipeline.sentiment import (
    DEFAULT_SENTIMENT_MODEL,
    DISTILBERT_MODEL,
    DISTILBERT_NEUTRAL_THRESHOLD,
    MAX_TOKEN_LENGTH,
    load_sentiment_model,
    predict_sentiment,
)
from pipeline.themes import (
    DELIVERY_HYBRID_THRESHOLD,
    METHOD,
    SENTENCE_SIMILARITY_THRESHOLD,
    THEME_NAMES,
    THEME_SIMILARITY_THRESHOLD,
    clear_sentence_cache,
    get_default_threshold,
    load_theme_model,
    predict_themes_detailed,
)
from pipeline.validate import estimate_non_english_ratio, load_and_validate_csv

DEFAULT_LABELS_PATH = Path("data/to_label.csv")
DEFAULT_ROMAN_URDU_PATH = Path("data/roman_urdu_placeholder.csv")
DEFAULT_STAR_SAMPLE_PATH = Path("data/reviews_sample.csv")
DEFAULT_OUT_PATH = Path("results/eval.md")

SENTIMENT_CLASSES = ["negative", "neutral", "positive"]
VALID_SENTIMENTS = set(SENTIMENT_CLASSES)
MIN_RELIABLE_SUPPORT = 5

THEME_SENSITIVITY_GRID = [0.35, 0.40, 0.45, 0.50, 0.55]
DISTILBERT_SENSITIVITY_GRID = [0.60, 0.65, 0.75, 0.85, 0.90]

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


class LabelFileError(ValueError):
    """Raised when a hand-labeled CSV contains missing or invalid labels."""


def load_strict_labeled_csv(path: Path, require_themes: bool = True) -> pd.DataFrame:
    """Load and strictly validate a hand-labeled CSV file (no row cap).

    Raises LabelFileError with clear, specific row details if any true_sentiment
    cell is empty or outside {'positive', 'neutral', 'negative'}.
    """
    if not path.exists():
        raise LabelFileError(f"Labeled file not found: {path}")

    df = pd.read_csv(path, keep_default_na=False)
    required = ["review", "true_sentiment"] + (["true_themes"] if require_themes else [])
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise LabelFileError(
            f"{path} is missing required column(s): {', '.join(missing_cols)}. "
            f"Found columns: {', '.join(df.columns)}."
        )

    if len(df) == 0:
        raise LabelFileError(f"{path} has headers only (0 rows). Please add labeled reviews first.")

    id_col = "review_id" if "review_id" in df.columns else None
    empty_reviews: list[str] = []
    empty_sent: list[str] = []
    invalid_sent: list[str] = []

    norm_sents: list[str] = []
    for idx, row in df.iterrows():
        row_tag = str(row[id_col]) if id_col else f"row {idx + 2}"
        rev = str(row["review"]).strip()
        raw_s = str(row["true_sentiment"]).strip().lower()
        if not rev:
            empty_reviews.append(row_tag)
        if not raw_s:
            empty_sent.append(row_tag)
        elif raw_s not in VALID_SENTIMENTS:
            invalid_sent.append(f"{row_tag}='{row['true_sentiment']}'")
        norm_sents.append(raw_s)

    errors: list[str] = []
    if empty_reviews:
        errors.append(
            f"Empty review text in {len(empty_reviews)} row(s): {', '.join(empty_reviews[:10])}"
            + ("..." if len(empty_reviews) > 10 else "")
        )
    if empty_sent:
        errors.append(
            f"Empty true_sentiment cell(s) in {len(empty_sent)} row(s): {', '.join(empty_sent[:10])}"
            + ("..." if len(empty_sent) > 10 else "")
            + ". Every row must be labeled 'positive', 'neutral', or 'negative'."
        )
    if invalid_sent:
        errors.append(
            f"Invalid true_sentiment value(s) in {len(invalid_sent)} row(s): {', '.join(invalid_sent[:10])}"
            + ("..." if len(invalid_sent) > 10 else "")
            + ". Allowed values are strictly: positive, neutral, negative."
        )

    if errors:
        raise LabelFileError(f"Label validation failed for {path}:\n  - " + "\n  - ".join(errors))

    out = df.copy()
    out["review"] = out["review"].astype(str).str.strip()
    out["true_sentiment"] = norm_sents
    if not id_col:
        out["review_id"] = [f"R{i:03d}" for i in range(1, len(out) + 1)]
    return out


def parse_theme_labels(raw: str) -> tuple[set[str], list[str]]:
    """Parse multi-label true_themes string; return (valid_set, unknown_tokens)."""
    text = str(raw).strip().lower()
    if not text or text in ("none", "n/a", "na", "-", "other", "general"):
        return set(), []
    parts = [p.strip() for p in re.split(r"[,;|/]+", text) if p.strip()]
    valid: set[str] = set()
    unknown: list[str] = []
    for part in parts:
        mapped = THEME_ALIASES.get(part)
        if mapped in THEME_NAMES:
            valid.add(mapped)
        else:
            unknown.append(part)
    return valid, unknown


def compute_theme_metrics(
    true_sets: list[set[str]],
    pred_sets: list[set[str]],
) -> tuple[list[dict], dict]:
    per_theme: list[dict] = []
    for theme in THEME_NAMES:
        y_t = [1 if theme in ts else 0 for ts in true_sets]
        y_p = [1 if theme in ps else 0 for ps in pred_sets]
        support = int(sum(y_t))
        p, r, f1, _ = precision_recall_fscore_support(y_t, y_p, average="binary", zero_division=0)
        note = "not reliably measured" if support < MIN_RELIABLE_SUPPORT else ""
        per_theme.append(
            {
                "theme": theme,
                "support": support,
                "predicted": int(sum(y_p)),
                "precision": float(p),
                "recall": float(r),
                "f1": float(f1),
                "note": note,
            }
        )

    y_true_flat = [1 if t in ts else 0 for ts in true_sets for t in THEME_NAMES]
    y_pred_flat = [1 if t in ps else 0 for ps in pred_sets for t in THEME_NAMES]
    micro_p, micro_r, micro_f1, _ = precision_recall_fscore_support(
        y_true_flat, y_pred_flat, average="binary", zero_division=0
    )
    rel_f1s = [row["f1"] for row in per_theme if row["support"] >= MIN_RELIABLE_SUPPORT]
    all_f1s = [row["f1"] for row in per_theme]
    summary = {
        "micro_p": float(micro_p),
        "micro_r": float(micro_r),
        "micro_f1": float(micro_f1),
        "macro_f1_reliable": sum(rel_f1s) / len(rel_f1s) if rel_f1s else 0.0,
        "macro_f1_all": sum(all_f1s) / len(all_f1s) if all_f1s else 0.0,
        "reliable_count": len(rel_f1s),
    }
    return per_theme, summary


def evaluate_theme_sensitivity(
    sim_matrix: np.ndarray,
    true_sets: list[set[str]],
    method: str,
) -> list[dict]:
    deliv_col = THEME_NAMES.index("delivery")
    rows: list[dict] = []
    for th in THEME_SENSITIVITY_GRID:
        pred_sets: list[set[str]] = []
        for row_sims in sim_matrix:
            chosen: set[str] = set()
            for idx, t_name in enumerate(THEME_NAMES):
                cutoff = DELIVERY_HYBRID_THRESHOLD if (method == "sentence_level" and idx == deliv_col) else th
                if float(row_sims[idx]) >= cutoff:
                    chosen.add(t_name)
            pred_sets.append(chosen)
        _, summary = compute_theme_metrics(true_sets, pred_sets)
        rows.append(
            {
                "threshold": th,
                "is_default": abs(th - get_default_threshold(method)) < 1e-6,
                **summary,
            }
        )
    return rows


def evaluate_distilbert_sensitivity(
    texts: list[str],
    y_true: list[str],
) -> list[dict]:
    """Run DistilBERT SST-2 once and evaluate neutral-confidence threshold sensitivity."""
    load_sentiment_model(DISTILBERT_MODEL)
    # Run once with threshold=0.0 to get raw binary winner + confidence (max_prob)
    raw = predict_sentiment(
        texts,
        model_name=DISTILBERT_MODEL,
        neutral_threshold=0.0,
        max_length=MAX_TOKEN_LENGTH,
        head_tail=True,
    )
    raw_labels = raw["sentiment"]
    raw_confs = raw["confidence"]

    rows: list[dict] = []
    for th in DISTILBERT_SENSITIVITY_GRID:
        y_pred = ["neutral" if c < th else lbl for lbl, c in zip(raw_labels, raw_confs)]
        acc = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, labels=SENTIMENT_CLASSES, average="macro", zero_division=0))
        _, recalls, _, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=SENTIMENT_CLASSES, zero_division=0
        )
        neu_pred_cnt = sum(1 for p in y_pred if p == "neutral")
        rows.append(
            {
                "threshold": th,
                "is_default": abs(th - DISTILBERT_NEUTRAL_THRESHOLD) < 1e-6,
                "accuracy": acc,
                "macro_f1": macro_f1,
                "neutral_recall": float(recalls[1]),
                "neutral_predicted": neu_pred_cnt,
            }
        )
    return rows


def run_roman_urdu_eval(path: Path) -> dict | None:
    if not path.exists():
        return None
    raw_df = pd.read_csv(path, keep_default_na=False)
    if len(raw_df) == 0:
        return None

    df = load_strict_labeled_csv(path, require_themes=False)
    texts = df["review"].tolist()
    y_true = df["true_sentiment"].tolist()
    out = predict_sentiment(
        texts,
        model_name=DEFAULT_SENTIMENT_MODEL,
        max_length=MAX_TOKEN_LENGTH,
        head_tail=True,
    )
    y_pred = out["sentiment"]
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=SENTIMENT_CLASSES, average="macro", zero_division=0))
    non_en_ratio = estimate_non_english_ratio(texts)
    return {
        "path": str(path),
        "n": len(texts),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "non_english_ratio": non_en_ratio,
        "warning_triggered": non_en_ratio >= 0.30,
    }


def run_star_sanity_check(path: Path) -> dict | None:
    if not path.exists():
        return None
    val = load_and_validate_csv(path, max_rows=None)
    if not val.has_rating:
        return None
    df = val.df.dropna(subset=["rating"]).copy()
    texts = df["review"].tolist()
    star_sent = [
        "negative" if r <= 2 else ("neutral" if r == 3 else "positive")
        for r in df["rating"].tolist()
    ]
    t0 = time.perf_counter()
    out = predict_sentiment(
        texts,
        model_name=DEFAULT_SENTIMENT_MODEL,
        max_length=MAX_TOKEN_LENGTH,
        head_tail=True,
    )
    elapsed = time.perf_counter() - t0
    y_pred = out["sentiment"]
    agree_all = float(accuracy_score(star_sent, y_pred))

    # Also compute agreement on non-3-star (1,2,4,5) reviews where stars align more tightly with polarity
    polar_mask = [r != 3 for r in df["rating"].tolist()]
    polar_true = [s for s, keep in zip(star_sent, polar_mask) if keep]
    polar_pred = [p for p, keep in zip(y_pred, polar_mask) if keep]
    agree_polar = float(accuracy_score(polar_true, polar_pred)) if polar_true else 0.0

    return {
        "path": str(path),
        "n": len(texts),
        "agreement_all": agree_all,
        "agreement_polar": agree_polar,
        "elapsed": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Feedback Radar pipeline on hand-labeled reviews.")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH, help="Hand-labeled CSV (default: data/to_label.csv)")
    parser.add_argument("--roman-urdu", type=Path, default=DEFAULT_ROMAN_URDU_PATH, help="Optional Roman Urdu labeled CSV")
    parser.add_argument("--star-sample", type=Path, default=DEFAULT_STAR_SAMPLE_PATH, help="Sample CSV with ratings for secondary sanity check")
    parser.add_argument("--skip-star-check", action="store_true", help="Skip the 2,000-row secondary star-rating sanity check")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Output Markdown path (default: results/eval.md)")
    args = parser.parse_args()

    try:
        df = load_strict_labeled_csv(args.labels, require_themes=True)
    except LabelFileError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    texts = df["review"].tolist()
    y_true_sent = df["true_sentiment"].tolist()

    true_theme_sets: list[set[str]] = []
    unknown_theme_notes: list[str] = []
    for idx, raw_th in enumerate(df["true_themes"].tolist()):
        tset, unk = parse_theme_labels(raw_th)
        true_theme_sets.append(tset)
        if unk:
            unknown_theme_notes.append(f"{df.iloc[idx]['review_id']}: {unk}")

    if unknown_theme_notes:
        print(
            f"WARNING: Unrecognized theme token(s) ignored (valid themes: {THEME_NAMES}): "
            + "; ".join(unknown_theme_notes[:5]),
            file=sys.stderr,
        )

    # Run final pipeline (max_rows=None — full labeled file)
    load_sentiment_model(DEFAULT_SENTIMENT_MODEL)
    load_theme_model()

    t_s0 = time.perf_counter()
    sent_out = predict_sentiment(
        texts,
        model_name=DEFAULT_SENTIMENT_MODEL,
        max_length=MAX_TOKEN_LENGTH,
        head_tail=True,
    )
    t_sent = time.perf_counter() - t_s0
    y_pred_sent = sent_out["sentiment"]

    clear_sentence_cache()
    t_th0 = time.perf_counter()
    pred_theme_lists, sim_matrix, _ = predict_themes_detailed(
        texts,
        method=METHOD,
        use_cache=False,
    )
    t_theme = time.perf_counter() - t_th0
    pred_theme_sets = [set(lst) for lst in pred_theme_lists]

    # 1. Sentiment metrics
    sent_acc = float(accuracy_score(y_true_sent, y_pred_sent))
    sent_macro_f1 = float(f1_score(y_true_sent, y_pred_sent, labels=SENTIMENT_CLASSES, average="macro", zero_division=0))
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true_sent, y_pred_sent, labels=SENTIMENT_CLASSES, zero_division=0
    )
    cm = confusion_matrix(y_true_sent, y_pred_sent, labels=SENTIMENT_CLASSES)

    # 2. Theme metrics
    theme_rows, theme_summary = compute_theme_metrics(true_theme_sets, pred_theme_sets)

    # 3. Sensitivity tables (sensitivity ONLY — no threshold was tuned on these labels)
    theme_sens = evaluate_theme_sensitivity(sim_matrix, true_theme_sets, METHOD)
    distil_sens = evaluate_distilbert_sensitivity(texts, y_true_sent)

    # 4. Optional Roman Urdu evaluation
    roman_urdu_res = None
    if args.roman_urdu:
        try:
            roman_urdu_res = run_roman_urdu_eval(args.roman_urdu)
        except LabelFileError as exc:
            print(f"ERROR in Roman Urdu file: {exc}", file=sys.stderr)
            sys.exit(1)

    # 5. Optional secondary star-rating sanity check
    star_res = None if args.skip_star_check else run_star_sanity_check(args.star_sample)

    # Read exact label provenance from data/labels_review.csv if available
    provenance_note = "Evaluation labels in `data/to_label.csv` were first drafted by an AI assistant, then reviewed and corrected by the author."
    review_log_path = Path("data/labels_review.csv")
    if review_log_path.exists():
        rl_df = pd.read_csv(review_log_path).fillna("")
        n_rev = int((rl_df["reviewed"].astype(str).str.strip().str.lower() == "yes").sum())
        n_chg = int((rl_df["changed"].astype(str).str.strip().str.lower() == "yes").sum())
        provenance_note = (
            f"Evaluation labels in `{args.labels}` were first drafted by an AI assistant, "
            f"then reviewed and corrected by the author (`{n_rev} / {len(rl_df)}` reviewed, `{n_chg}` changed)."
        )

    # Render Markdown report
    lines: list[str] = [
        "# Pipeline Evaluation Report",
        "",
        f"- **Labeled dataset:** `{args.labels}` (**{len(texts)}** reviews, full file `max_rows=None`)",
        f"- **Sentiment model:** `{DEFAULT_SENTIMENT_MODEL}` (256-token head+tail truncation, `{t_sent:.2f}s` local CPU)",
        f"- **Theme method:** `{METHOD}` (`sentence-transformers/all-MiniLM-L6-v2`, standard threshold `{get_default_threshold(METHOD):.2f}`, delivery hybrid `{DELIVERY_HYBRID_THRESHOLD:.2f}`, wait-time masked, `{t_theme:.2f}s` local CPU)",
        f"- **Label provenance & leakage disclosure:** {provenance_note} **No threshold was tuned on these labels.** Sensitivity tables below are for post-hoc transparency only.",
        "",
        "---",
        "",
        "## 1. Sentiment Evaluation (English Labeled Set)",
        "",
        f"- **Accuracy:** **{sent_acc:.3f}** ({int(round(sent_acc * len(texts)))}/{len(texts)})",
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
            "## 2. Theme Evaluation (Multi-Label)",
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
            "## 3. Threshold Sensitivity Tables (Sensitivity Only — NOT Used for Tuning)",
            "",
            "> **Note:** Both `SENTENCE_SIMILARITY_THRESHOLD = 0.45` and `DISTILBERT_NEUTRAL_THRESHOLD = 0.75` "
            "were chosen up front without looking at these labels. The tables below show sensitivity only.",
            "",
            f"### 3a. Theme Similarity Threshold Sensitivity (`{METHOD}`, delivery hybrid fixed at `{DELIVERY_HYBRID_THRESHOLD:.2f}`)",
            "",
            "| Threshold | Micro-P | Micro-R | Micro-F1 | Macro-F1 (support >= 5) | Note |",
            "| ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for r in theme_sens:
        tag = "**upfront default**" if r["is_default"] else ""
        lines.append(
            f"| {r['threshold']:.2f} | {r['micro_p']:.3f} | {r['micro_r']:.3f} | "
            f"{r['micro_f1']:.3f} | {r['macro_f1_reliable']:.3f} | {tag} |"
        )

    lines.extend(
        [
            "",
            f"### 3b. DistilBERT Neutral-Confidence Threshold Sensitivity (`{DISTILBERT_MODEL}`)",
            "",
            "| Neutral Threshold | Accuracy | Macro-F1 | Neutral Recall | Predicted Neutral | Note |",
            "| ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for r in distil_sens:
        tag = "**upfront default**" if r["is_default"] else ""
        lines.append(
            f"| {r['threshold']:.2f} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | "
            f"{r['neutral_recall']:.3f} | {r['neutral_predicted']} | {tag} |"
        )

    lines.extend(["", "---", "", "## 4. Roman Urdu / Mixed-Language Stretch Evaluation", ""])
    if roman_urdu_res is not None:
        delta_acc = roman_urdu_res["accuracy"] - sent_acc
        delta_f1 = roman_urdu_res["macro_f1"] - sent_macro_f1
        lines.extend(
            [
                f"Evaluated `{roman_urdu_res['path']}` (**{roman_urdu_res['n']}** reviews) alongside the English labeled set:",
                "",
                "| Dataset | Rows | Accuracy | Macro-F1 | Delta vs. English Accuracy |",
                "| :--- | ---: | ---: | ---: | ---: |",
                f"| English (`{args.labels}`) | {len(texts)} | {sent_acc:.3f} | {sent_macro_f1:.3f} | — |",
                f"| Roman Urdu / Mixed (`{roman_urdu_res['path']}`) | {roman_urdu_res['n']} | "
                f"{roman_urdu_res['accuracy']:.3f} | {roman_urdu_res['macro_f1']:.3f} | {delta_acc:+.3f} (Macro-F1 {delta_f1:+.3f}) |",
                "",
                f"- Automatic non-English detector: `{roman_urdu_res['non_english_ratio'] * 100:.0f}%` flagged non-English "
                f"(UI warning triggered: **{'Yes' if roman_urdu_res['warning_triggered'] else 'No'}**).",
            ]
        )
    else:
        lines.append(
            f"*Skipped: `{args.roman_urdu}` has 0 labeled rows. Add reviews (`review,true_sentiment`) and re-run `evaluate.py` to compare against English.*"
        )

    if star_res is not None:
        lines.extend(
            [
                "",
                "---",
                "",
                "## 5. Secondary Sanity Check: Agreement with Yelp Star Ratings",
                "",
                "> **Important:** Star ratings are **NOT ground truth** (3-star reviews are often mixed or mildly negative, "
                "and 4-star reviews frequently include complaints). This check is a secondary sanity check only.",
                "",
                f"- **Dataset:** `{star_res['path']}` (**{star_res['n']:,}** reviews, `{star_res['elapsed']:.1f}s` local CPU)",
                f"- **3-class agreement** (`1–2★ -> negative`, `3★ -> neutral`, `4–5★ -> positive`): **{star_res['agreement_all']:.3f}** ({star_res['agreement_all'] * 100:.1f}%)",
                f"- **Polar agreement** (`1–2★` vs. `4–5★`, excluding 3-star reviews): **{star_res['agreement_polar']:.3f}** ({star_res['agreement_polar'] * 100:.1f}%)",
            ]
        )

    lines.append("")
    md = "\n".join(lines)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md, encoding="utf-8")
    print(f"Saved evaluation report to {args.out}")


if __name__ == "__main__":
    main()

"""Export misclassified sentiment and theme cases for human failure analysis.

Reads the hand-labeled CSV (default: data/to_label.csv) with `max_rows=None`,
runs the final pipeline, and writes all misclassified sentiment and theme cases
(with review text, true label, predicted label, and confidence / similarity score)
to results/failures.md so the human owner can pick and explain 5+ failures.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from evaluate import (
    LabelFileError,
    load_strict_labeled_csv,
    parse_theme_labels,
)
from pipeline.sentiment import (
    DEFAULT_SENTIMENT_MODEL,
    MAX_TOKEN_LENGTH,
    load_sentiment_model,
    predict_sentiment,
)
from pipeline.themes import (
    DELIVERY_HYBRID_THRESHOLD,
    METHOD,
    THEME_NAMES,
    clear_sentence_cache,
    get_default_threshold,
    load_theme_model,
    predict_themes_detailed,
)

DEFAULT_LABELS_PATH = Path("data/to_label.csv")
DEFAULT_OUT_PATH = Path("results/failures.md")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export misclassified reviews for human failure analysis.")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH, help="Hand-labeled CSV (default: data/to_label.csv)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Output Markdown path (default: results/failures.md)")
    args = parser.parse_args()

    try:
        df = load_strict_labeled_csv(args.labels, require_themes=True)
    except LabelFileError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    texts = df["review"].tolist()
    review_ids = df["review_id"].tolist()
    y_true_sent = df["true_sentiment"].tolist()
    true_theme_sets = [parse_theme_labels(raw)[0] for raw in df["true_themes"].tolist()]

    load_sentiment_model(DEFAULT_SENTIMENT_MODEL)
    load_theme_model()

    sent_out = predict_sentiment(
        texts,
        model_name=DEFAULT_SENTIMENT_MODEL,
        max_length=MAX_TOKEN_LENGTH,
        head_tail=True,
    )
    clear_sentence_cache()
    pred_theme_lists, sim_matrix, best_sents = predict_themes_detailed(
        texts,
        method=METHOD,
        use_cache=False,
    )

    # Collect sentiment failures (sorted by highest model confidence first)
    sent_failures: list[dict] = []
    for i in range(len(texts)):
        pred_s = sent_out["sentiment"][i]
        if pred_s != y_true_sent[i]:
            sent_failures.append(
                {
                    "id": review_ids[i],
                    "review": texts[i],
                    "true": y_true_sent[i],
                    "pred": pred_s,
                    "confidence": sent_out["confidence"][i],
                    "neg_score": sent_out["neg_score"][i],
                    "pos_score": sent_out["pos_score"][i],
                }
            )
    sent_failures.sort(key=lambda x: -x["confidence"])

    # Collect theme failures (any review with >= 1 false positive or false negative theme)
    theme_failures: list[dict] = []
    for i in range(len(texts)):
        true_set = true_theme_sets[i]
        pred_set = set(pred_theme_lists[i])
        fps = sorted(pred_set - true_set)
        fns = sorted(true_set - pred_set)
        if not fps and not fns:
            continue

        fp_details = []
        for t in fps:
            col = THEME_NAMES.index(t)
            score = float(sim_matrix[i, col])
            trig = best_sents[i].get(t, "")
            if len(trig) > 160:
                trig = trig[:159] + "…"
            fp_details.append(f"`{t}` (sim={score:.3f}; trigger: *\"{trig}\"*)")

        fn_details = []
        for t in fns:
            col = THEME_NAMES.index(t)
            score = float(sim_matrix[i, col])
            score_str = "no delivery keyword" if (t == "delivery" and score < 0.0) else f"max_sim={score:.3f}"
            fn_details.append(f"`{t}` ({score_str})")

        theme_failures.append(
            {
                "id": review_ids[i],
                "review": texts[i],
                "true_themes": ", ".join(sorted(true_set)) if true_set else "(none)",
                "pred_themes": ", ".join(sorted(pred_set)) if pred_set else "(none)",
                "fp_details": fp_details,
                "fn_details": fn_details,
                "error_count": len(fps) + len(fns),
            }
        )
    theme_failures.sort(key=lambda x: -x["error_count"])

    lines: list[str] = [
        "# Failure Analysis Candidates",
        "",
        f"- **Source labels:** `{args.labels}` (**{len(texts)}** reviews, `max_rows=None`)",
        f"- **Sentiment model:** `{DEFAULT_SENTIMENT_MODEL}` — **{len(sent_failures)}** sentiment misclassifications",
        f"- **Theme method:** `{METHOD}` (std `>= {get_default_threshold(METHOD):.2f}`, delivery hybrid `>= {DELIVERY_HYBRID_THRESHOLD:.2f}`) — **{len(theme_failures)}** reviews with at least one theme error",
        "",
        "---",
        "",
        "## 1. Misclassified Sentiment Cases (Highest-Confidence Errors First)",
        "",
    ]

    if not sent_failures:
        lines.append("No sentiment misclassifications found on this dataset.")
    else:
        for idx, f in enumerate(sent_failures, 1):
            lines.extend(
                [
                    f"### S{idx}. `{f['id']}` — True: `{f['true']}` | Predicted: `{f['pred']}` (confidence: `{f['confidence']:.3f}`, neg=`{f['neg_score']:.3f}`, pos=`{f['pos_score']:.3f}`)",
                    f"> {f['review']}",
                    "",
                ]
            )

    lines.extend(["---", "", "## 2. Misclassified Theme Cases (False Positives & False Negatives)", ""])
    if not theme_failures:
        lines.append("No theme misclassifications found on this dataset.")
    else:
        for idx, f in enumerate(theme_failures, 1):
            lines.extend(
                [
                    f"### T{idx}. `{f['id']}` — True: `{f['true_themes']}` | Predicted: `{f['pred_themes']}`",
                    f"> {f['review']}",
                    "",
                ]
            )
            if f["fp_details"]:
                lines.append("- **False Positives (predicted but not labeled):** " + "; ".join(f["fp_details"]))
            if f["fn_details"]:
                lines.append("- **False Negatives (labeled but missed):** " + "; ".join(f["fn_details"]))
            lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 3. Human Failure-Case Explanations (5+ Cases — Author Section)",
            "",
            "*To be written by the human project owner after reviewing the misclassified cases above.*",
            "",
        ]
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(
        f"Saved failure analysis ({len(sent_failures)} sentiment errors, {len(theme_failures)} theme error rows) to {args.out}"
    )


if __name__ == "__main__":
    main()

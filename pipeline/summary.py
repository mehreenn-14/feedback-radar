"""Step 4: Non-generative Fix-First ranking, quotes, template summary, and Plotly charts."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import plotly.graph_objects as go

from .config import load_shared_config
from .themes import THEME_NAMES

_CFG = load_shared_config()

THEME_DISPLAY_NAMES: dict[str, str] = {
    entry["key"]: entry["display"] for entry in _CFG["themes"]
}

# Named constants loaded from space/themes.json for flagging high-negative-rate themes (>50% negative)
SERIOUS_NEG_PCT_THRESHOLD = float(_CFG["severity"]["serious_neg_pct_threshold"])
MIN_MENTIONS_TO_JUDGE = int(_CFG["severity"]["min_mentions_to_judge"])
LOW_VOLUME_MIN_MENTIONS = int(_CFG["severity"]["low_volume_min_mentions"])
LOW_VOLUME_SHARE = float(_CFG["severity"]["low_volume_share"])


@dataclass
class SummaryResult:
    fix_first_df: pd.DataFrame
    plain_english_summary: str
    quotes_markdown: str


def _truncate_quote(text: str, max_chars: int = 220) -> str:
    clean = " ".join(str(text).split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 1].rsplit(" ", 1)[0] + "…"


def build_summary(results_df: pd.DataFrame, max_quotes: int = 3) -> SummaryResult:
    """Build non-generative Fix-First table, negative quotes, and plain-English paragraph.

    Expects results_df to have columns:
      - review (str)
      - sentiment ("negative" | "neutral" | "positive")
      - neg_score (float)
      - themes_list (list[str])
    """
    total_reviews = len(results_df)
    pos_total = int((results_df["sentiment"] == "positive").sum())
    neu_total = int((results_df["sentiment"] == "neutral").sum())
    neg_total = int((results_df["sentiment"] == "negative").sum())

    low_volume_cutoff = max(LOW_VOLUME_MIN_MENTIONS, int(LOW_VOLUME_SHARE * total_reviews))
    rows = []
    theme_quotes: dict[str, list[str]] = {}

    for theme in THEME_NAMES:
        mask = results_df["themes_list"].apply(lambda tlist: theme in tlist)
        sub = results_df[mask]
        mentions = len(sub)
        neg_cnt = int((sub["sentiment"] == "negative").sum())
        neu_cnt = int((sub["sentiment"] == "neutral").sum())
        pos_cnt = int((sub["sentiment"] == "positive").sum())

        neg_share = (neg_cnt / mentions) if mentions > 0 else 0.0
        pct_neg = round(neg_share * 100.0, 1)
        # Fix-first priority score = negative_share * volume (= number of negative mentions)
        fix_score = neg_share * mentions

        if mentions < MIN_MENTIONS_TO_JUDGE:
            severity = "Too few to judge"
        elif pct_neg > SERIOUS_NEG_PCT_THRESHOLD:
            severity = "Serious (low volume)" if mentions < low_volume_cutoff else "Serious"
        else:
            severity = ""

        # Pick 2-3 most negative quotes (highest neg_score among negative mentions)
        neg_sub = sub[sub["sentiment"] == "negative"].sort_values(by="neg_score", ascending=False)
        quotes = [_truncate_quote(q) for q in neg_sub["review"].head(max_quotes).tolist()]
        theme_quotes[theme] = quotes

        rows.append(
            {
                "theme_key": theme,
                "Theme": THEME_DISPLAY_NAMES.get(theme, theme.title()),
                "Mentions": mentions,
                "% Negative": pct_neg,
                "Negative": neg_cnt,
                "Neutral": neu_cnt,
                "Positive": pos_cnt,
                "Severity": severity,
                "Fix-First Score": round(fix_score, 1),
                "Top Negative Example": quotes[0] if quotes else "No negative mentions",
            }
        )

    fix_df = pd.DataFrame(rows).sort_values(
        by=["Fix-First Score", "% Negative", "Mentions"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    fix_df.insert(0, "Priority", range(1, len(fix_df) + 1))

    # Build plain-English template summary (NO generative LLM)
    parts: list[str] = []
    if total_reviews > 0:
        parts.append(
            f"Analyzed **{total_reviews:,} reviews**: "
            f"**{pos_total / total_reviews * 100:.1f}% positive** ({pos_total:,}), "
            f"**{neu_total / total_reviews * 100:.1f}% neutral** ({neu_total:,}), and "
            f"**{neg_total / total_reviews * 100:.1f}% negative** ({neg_total:,})."
        )

    active_neg = fix_df[fix_df["Negative"] > 0]
    if len(active_neg) == 0:
        parts.append("No negative theme clusters were detected in this dataset.")
    else:
        top = active_neg.iloc[0]
        parts.append(
            f"**{top['Theme']}** is the biggest problem to fix first: "
            f"**{int(top['Negative']):,} of {int(top['Mentions']):,} mentions ({top['% Negative']:.1f}%)** are negative."
        )
        if len(active_neg) >= 2:
            second = active_neg.iloc[1]
            parts.append(
                f"Next priority is **{second['Theme']}** "
                f"({int(second['Negative']):,} of {int(second['Mentions']):,} mentions negative, {second['% Negative']:.1f}%)."
            )
        if len(active_neg) >= 3:
            third = active_neg.iloc[2]
            parts.append(
                f"**{third['Theme']}** ranks third "
                f"({int(third['Negative']):,} of {int(third['Mentions']):,} mentions negative, {third['% Negative']:.1f}%)."
            )

    # Highlight what customers love most (highest positive share among themes with >= 5 mentions, or max positive count)
    mentioned = fix_df[fix_df["Mentions"] > 0].copy()
    if len(mentioned) > 0:
        mentioned["pct_positive"] = mentioned["Positive"] / mentioned["Mentions"] * 100.0
        strong_pos = mentioned[mentioned["Mentions"] >= min(5, max(1, total_reviews // 20))]
        best = (strong_pos if len(strong_pos) > 0 else mentioned).sort_values(
            by=["pct_positive", "Positive"], ascending=[False, False]
        ).iloc[0]
        if best["Positive"] > 0:
            parts.append(
                f"Customers are happiest with **{best['Theme']}**: "
                f"**{int(best['Positive']):,} of {int(best['Mentions']):,} mentions ({best['pct_positive']:.1f}%)** are positive."
            )

    zero_themes = fix_df[fix_df["Mentions"] == 0]["Theme"].tolist()
    if zero_themes:
        parts.append(f"No reviews matched: {', '.join(zero_themes)}.")

    plain_english_summary = " ".join(parts)

    # Format 2-3 most negative quotes per theme in priority order
    quote_lines: list[str] = ["### Most Negative Customer Quotes by Theme (Fix-First Order)"]
    for _, row in fix_df.iterrows():
        t_key = row["theme_key"]
        quotes = theme_quotes.get(t_key, [])
        if not quotes:
            continue
        quote_lines.append(
            f"\n**{int(row['Priority'])}. {row['Theme']}** — "
            f"{int(row['Negative']):,} negative of {int(row['Mentions']):,} mentions ({row['% Negative']:.1f}%)"
        )
        for q in quotes:
            quote_lines.append(f'- "{q}"')

    if len(quote_lines) == 1:
        quote_lines.append("\nNo negative customer quotes found for any theme.")

    display_df = fix_df.drop(columns=["theme_key", "Fix-First Score"])
    return SummaryResult(
        fix_first_df=display_df,
        plain_english_summary=plain_english_summary,
        quotes_markdown="\n".join(quote_lines),
    )


def create_theme_sentiment_chart(fix_first_df: pd.DataFrame) -> go.Figure:
    """Create a stacked horizontal bar chart of sentiment counts by theme."""
    plot_df = fix_first_df.iloc[::-1]  # Put Priority 1 at the top
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=plot_df["Theme"],
            x=plot_df["Negative"],
            name="Negative",
            orientation="h",
            marker_color="#d9534f",
        )
    )
    fig.add_trace(
        go.Bar(
            y=plot_df["Theme"],
            x=plot_df["Neutral"],
            name="Neutral",
            orientation="h",
            marker_color="#f0ad4e",
        )
    )
    fig.add_trace(
        go.Bar(
            y=plot_df["Theme"],
            x=plot_df["Positive"],
            name="Positive",
            orientation="h",
            marker_color="#5cb85c",
        )
    )
    fig.update_layout(
        barmode="stack",
        title="Sentiment by Theme (Ordered by Fix-First Priority)",
        xaxis_title="Number of Review Mentions",
        yaxis_title="",
        legend_title="Sentiment",
        height=380,
        margin=dict(l=20, r=20, t=50, b=40),
    )
    return fig


def create_monthly_trend_chart(results_df: pd.DataFrame, is_simulated_demo: bool = False) -> go.Figure | None:
    """Create a monthly sentiment trend chart when a valid `date` column exists."""
    if "date" not in results_df.columns:
        return None
    dates = pd.to_datetime(results_df["date"], errors="coerce")
    valid = results_df[dates.notna()].copy()
    if len(valid) == 0:
        return None
    valid["month"] = dates[dates.notna()].dt.to_period("M").astype(str)
    grouped = valid.groupby(["month", "sentiment"]).size().unstack(fill_value=0)
    for col in ("negative", "neutral", "positive"):
        if col not in grouped.columns:
            grouped[col] = 0
    grouped = grouped.sort_index()
    totals = grouped[["negative", "neutral", "positive"]].sum(axis=1)
    neg_pct = (grouped["negative"] / totals * 100.0).round(1)
    pos_pct = (grouped["positive"] / totals * 100.0).round(1)

    title = "Monthly Sentiment Trend"
    if is_simulated_demo:
        title += " (SIMULATED Demo Dates)"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=grouped.index,
            y=neg_pct,
            mode="lines+markers",
            name="% Negative",
            line=dict(color="#d9534f", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=grouped.index,
            y=pos_pct,
            mode="lines+markers",
            name="% Positive",
            line=dict(color="#5cb85c", width=2.5),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Month",
        yaxis_title="Share of Reviews (%)",
        yaxis=dict(range=[0, 100]),
        legend_title="Sentiment",
        height=360,
        margin=dict(l=20, r=20, t=50, b=40),
    )
    return fig

"""Step 1: CSV input loading, schema validation, encoding fallback, and language check."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import pandas as pd

REVIEW_COLUMN_ALIASES = (
    "review",
    "text",
    "comment",
    "reviews",
    "feedback",
    "review_text",
    "customer_review",
    "message",
    "body",
)
DATE_COLUMN_ALIASES = ("date", "review_date", "created_at", "timestamp", "visit_date")
RATING_COLUMN_ALIASES = ("rating", "stars", "star_rating", "score")
BRANCH_COLUMN_ALIASES = ("branch", "location", "store", "outlet", "restaurant_branch")

# Named constant: default row cap per UI/pipeline run for responsive free-CPU turnaround.
# Pass max_rows=None to process the full file (used by compare.py and evaluate.py).
DEFAULT_MAX_ROWS = 1000
DEFAULT_SAMPLE_SEED = 42

# Words used for lightweight heuristic language check (no extra model needed)
_ENGLISH_COMMON_WORDS = {
    "the", "and", "was", "for", "with", "this", "that", "were", "very", "good",
    "food", "service", "not", "but", "have", "had", "are", "you", "they", "our",
    "great", "place", "here", "from", "just", "there", "really", "order", "time",
    "would", "all", "one", "out", "about", "like", "back", "best", "nice", "bad",
}
_ROMAN_URDU_MARKERS = {
    "hai", "hain", "nahi", "nahin", "bohat", "bahut", "bht", "acha", "accha",
    "achha", "khana", "khaana", "bhi", "tha", "thi", "the", "mein", "main",
    "aur", "bilkul", "bekar", "bekaar", "zabardast", "maza", "mazaydar", "mazedar",
    "paisa", "paise", "waqt", "der", "garam", "thanda", "taza", "safai", "ganda",
    "mehnga", "sasta", "jaldi", "late", "kar", "kiya", "kya", "lekin", "magar",
    "yaar", "bhai", "dost", "behtareen", "bakwas", "ghatiya", "khush", "naraz",
    "milta", "mila", "aya", "aaya", "gaya", "karna", "hota", "hoti", "boht",
}
_WORD_RE = re.compile(r"[a-zA-Z]+")
_NON_ASCII_SCRIPT_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u0900-\u097F\u4E00-\u9FFF\u0400-\u04FF]")


@dataclass
class ValidationResult:
    df: pd.DataFrame
    original_row_count: int
    total_valid_rows: int
    was_sampled: bool
    blank_rows_dropped: int
    long_reviews_count: int
    encoding_used: str
    has_date: bool
    has_rating: bool
    has_branch: bool
    non_english_ratio: float
    non_english_warning: bool
    warnings: list[str] = field(default_factory=list)


class ValidationError(ValueError):
    """Plain-English validation error shown directly to the user."""


def _find_column(columns: list[str], aliases: tuple[str, ...]) -> str | None:
    normalized = {col.strip().lower().replace(" ", "_"): col for col in columns}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    return None


def _read_csv_bytes(raw_bytes: bytes) -> tuple[pd.DataFrame, str]:
    if not raw_bytes or not raw_bytes.strip():
        raise ValidationError(
            "This file is empty. Please upload a CSV file that contains a column of customer reviews."
        )

    # Detect obvious binary files (null bytes)
    if b"\x00" in raw_bytes[:4096]:
        raise ValidationError(
            "This file does not look like a plain CSV text file (binary bytes detected). "
            "Please export your spreadsheet as a CSV (.csv) file and try again."
        )

    last_err: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = raw_bytes.decode(encoding)
            df = pd.read_csv(io.StringIO(text), keep_default_na=True)
            return df, encoding
        except UnicodeDecodeError as exc:
            last_err = exc
            continue
        except pd.errors.EmptyDataError:
            raise ValidationError(
                "This CSV file has no columns or rows. Please upload a CSV with at least one review."
            )
        except pd.errors.ParserError as exc:
            raise ValidationError(
                f"Could not parse the CSV structure ({exc}). "
                "Please check that commas and quotes are properly formatted."
            )

    raise ValidationError(
        f"Could not decode this file with UTF-8 or Latin-1 encoding ({last_err}). "
        "Please re-save the file as UTF-8 CSV."
    )


def estimate_non_english_ratio(texts: list[str]) -> float:
    """Return fraction of reviews that appear to be non-English (non-Latin script or Roman Urdu/other)."""
    if not texts:
        return 0.0
    non_english_count = 0
    for text in texts:
        if not text:
            continue
        # Non-Latin script characters (Urdu/Arabic/Devanagari/CJK/Cyrillic)
        non_ascii_hits = len(_NON_ASCII_SCRIPT_RE.findall(text))
        if non_ascii_hits >= 4 or (len(text) > 0 and non_ascii_hits / len(text) > 0.15):
            non_english_count += 1
            continue

        words = [w.lower() for w in _WORD_RE.findall(text)]
        if len(words) < 3:
            continue
        en_hits = sum(1 for w in words if w in _ENGLISH_COMMON_WORDS)
        ru_hits = sum(1 for w in words if w in _ROMAN_URDU_MARKERS)

        # Roman Urdu heuristic: >=2 Roman Urdu markers and more/equal markers than English stopwords,
        # OR almost zero common English words in a review of >=6 words.
        if (ru_hits >= 2 and ru_hits >= en_hits) or (len(words) >= 6 and en_hits == 0):
            non_english_count += 1

    return non_english_count / len(texts)


def load_and_validate_csv(
    source: str | Path | BinaryIO | bytes,
    long_word_warning_threshold: int = 190,
    max_rows: int | None = DEFAULT_MAX_ROWS,
    sample_seed: int = DEFAULT_SAMPLE_SEED,
) -> ValidationResult:
    """Load and validate a restaurant reviews CSV file.

    When `max_rows` is set (default DEFAULT_MAX_ROWS = 1,000) and the CSV has more
    valid reviews than `max_rows`, a reproducible random sample is selected and a clear
    message is attached to `warnings`. Pass `max_rows=None` for full-file processing
    (e.g., in compare.py and evaluate.py).
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise ValidationError(f"File not found: {path}")
        raw_bytes = path.read_bytes()
    elif isinstance(source, bytes):
        raw_bytes = source
    else:
        raw_bytes = source.read()

    raw_df, encoding_used = _read_csv_bytes(raw_bytes)
    warnings: list[str] = []

    if encoding_used not in ("utf-8", "utf-8-sig"):
        warnings.append(
            f"File was not UTF-8; automatically decoded using {encoding_used.upper()} encoding."
        )

    if len(raw_df.columns) == 0:
        raise ValidationError("The CSV file has no column headers.")

    review_col = _find_column(list(raw_df.columns), REVIEW_COLUMN_ALIASES)
    if review_col is None:
        found_cols = ", ".join(str(c) for c in raw_df.columns[:10])
        raise ValidationError(
            "Could not find a review text column. "
            f"Expected a column named one of: {', '.join(REVIEW_COLUMN_ALIASES[:5])}. "
            f"Columns found in your file: {found_cols}."
        )

    original_row_count = len(raw_df)
    if original_row_count == 0:
        raise ValidationError(
            "The CSV file has headers but 0 review rows. Please add customer reviews and try again."
        )

    # Normalize output DataFrame
    out = pd.DataFrame()
    out["review"] = raw_df[review_col].fillna("").astype(str).str.strip()

    # Optional columns
    date_col = _find_column(list(raw_df.columns), DATE_COLUMN_ALIASES)
    rating_col = _find_column(list(raw_df.columns), RATING_COLUMN_ALIASES)
    branch_col = _find_column(list(raw_df.columns), BRANCH_COLUMN_ALIASES)

    has_date = False
    if date_col is not None:
        parsed_dates = pd.to_datetime(raw_df[date_col], errors="coerce")
        if parsed_dates.notna().any():
            out["date"] = parsed_dates.dt.strftime("%Y-%m-%d")
            has_date = True
        else:
            warnings.append(
                f"Found column '{date_col}', but could not parse valid dates; monthly trend chart will be skipped."
            )

    has_rating = False
    if rating_col is not None:
        parsed_ratings = pd.to_numeric(raw_df[rating_col], errors="coerce")
        if parsed_ratings.notna().any():
            out["rating"] = parsed_ratings
            has_rating = True

    has_branch = False
    if branch_col is not None:
        out["branch"] = raw_df[branch_col].fillna("").astype(str).str.strip()
        has_branch = True

    # Drop blank rows
    non_blank_mask = out["review"].str.len() > 0
    blank_rows_dropped = int((~non_blank_mask).sum())
    out = out[non_blank_mask].reset_index(drop=True)

    if len(out) == 0:
        raise ValidationError(
            f"All {original_row_count:,} rows in column '{review_col}' are blank. "
            "Please upload a CSV with non-empty review text."
        )

    if blank_rows_dropped > 0:
        warnings.append(f"Skipped {blank_rows_dropped:,} blank review row(s).")

    total_valid_rows = len(out)
    was_sampled = False
    if max_rows is not None and total_valid_rows > max_rows:
        out = out.sample(n=max_rows, random_state=sample_seed).reset_index(drop=True)
        was_sampled = True
        warnings.append(
            f"Analysed a random sample of {max_rows:,} of {total_valid_rows:,} reviews "
            f"(per-run row cap: {max_rows:,} for fast CPU turnaround)."
        )

    # Flag very long reviews that will be truncated to 256 tokens (head + tail)
    long_reviews_count = int(out["review"].apply(lambda t: len(t.split()) > long_word_warning_threshold).sum())
    if long_reviews_count > 0:
        warnings.append(
            f"{long_reviews_count:,} long review(s) exceed ~{long_word_warning_threshold} words "
            "and will be automatically truncated to 256 tokens (keeping start + end)."
        )

    # Non-English / Roman Urdu heuristic check
    non_english_ratio = estimate_non_english_ratio(out["review"].tolist())
    non_english_warning = non_english_ratio >= 0.30
    if non_english_warning:
        warnings.append(
            f"Language warning: about {non_english_ratio * 100:.0f}% of reviews in this file appear "
            "non-English (e.g., Urdu, Roman Urdu, or another language). Because the models are tuned "
            "for English, sentiment and theme accuracy may be noticeably lower."
        )

    return ValidationResult(
        df=out,
        original_row_count=original_row_count,
        total_valid_rows=total_valid_rows,
        was_sampled=was_sampled,
        blank_rows_dropped=blank_rows_dropped,
        long_reviews_count=long_reviews_count,
        encoding_used=encoding_used,
        has_date=has_date,
        has_rating=has_rating,
        has_branch=has_branch,
        non_english_ratio=non_english_ratio,
        non_english_warning=non_english_warning,
        warnings=warnings,
    )

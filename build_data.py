"""Build datasets for Feedback Radar from a streamed slice of Yelp/yelp_review_full.

Streams 20,000 rows first; if tightened restaurant filtering + delivery coverage
(>= 150 delivery/takeout reviews) cannot fill the 2,000-row sample, streams up to
MAX_STREAM_LIMIT (60,000) rows — never downloads the full 650,000-row dataset.

Outputs:
  - data/yelp_slice.csv              : Streamed raw rows (review, rating 1-5)
  - data/reviews_sample.csv          : ~2,000 restaurant reviews, PII-filtered, balanced 1-5 stars,
                                       >= 150 delivery/takeout reviews, ~20 long reviews (>400 words),
                                       plus SIMULATED date & branch columns (DEMO FILE ONLY)
  - data/stress_5000.csv             : 5,000-row scale test file sampled/duplicated from reviews_sample.csv
  - data/roman_urdu_placeholder.csv  : Header-only (review, true_sentiment) for user-authored Roman Urdu tests
  - data/to_label.csv                : 60 reviews with star ratings HIDDEN and empty true_sentiment/true_themes;
                                       preserves valid v1 review IDs when possible and prints NEW IDs vs v1
"""

from __future__ import annotations

import itertools
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset

SEED = 42
INITIAL_STREAM_LIMIT = 20_000
MAX_STREAM_LIMIT = 60_000
STREAM_STEP = 20_000

TARGET_TOTAL = 2_000
TARGET_LONG = 20
LONG_WORD_THRESHOLD = 400
MIN_WORDS = 5
MIN_RESTAURANT_KEYWORDS = 2
MIN_DELIVERY_IN_SAMPLE = 150

STRESS_ROWS = 5_000
DEMO_ROWS = 150
TO_LABEL_ROWS = 60
TARGET_TO_LABEL_DELIVERY = 9  # 8 to 10 reviews mentioning delivery or takeout

DATA_DIR = Path("data")
TO_LABEL_V1_PATH = DATA_DIR / "to_label_v1.csv"

# Canonical restaurant-related keywords (singular/plural mapped to canonical root so
# "pizza" and "pizzas" count as ONE distinct keyword, requiring >= 2 distinct concepts).
RESTAURANT_KEYWORD_GROUPS: dict[str, tuple[str, ...]] = {
    "food": ("food", "foods"),
    "menu": ("menu", "menus"),
    "waiter": ("waiter", "waiters"),
    "waitress": ("waitress", "waitresses"),
    "server": ("server", "servers", "waitstaff"),
    "dish": ("dish", "dishes"),
    "portion": ("portion", "portions"),
    "meal": ("meal", "meals"),
    "dinner": ("dinner", "dinners"),
    "lunch": ("lunch", "lunches"),
    "breakfast": ("breakfast", "brunch"),
    "restaurant": ("restaurant", "restaurants", "eatery", "bistro", "diner"),
    "appetizer": ("appetizer", "appetizers"),
    "entree": ("entree", "entrees"),
    "dessert": ("dessert", "desserts"),
    "chef": ("chef", "chefs"),
    "kitchen": ("kitchen",),
    "burger": ("burger", "burgers"),
    "pizza": ("pizza", "pizzas"),
    "pasta": ("pasta", "gnocchi", "ravioli", "lasagna", "spaghetti"),
    "sushi": ("sushi", "sashimi"),
    "salad": ("salad", "salads"),
    "soup": ("soup", "soups"),
    "steak": ("steak", "steaks"),
    "taco": ("taco", "tacos", "burrito", "burritos", "enchilada", "enchiladas"),
    "sandwich": ("sandwich", "sandwiches", "hoagie", "sub", "panini"),
    "fries": ("fries",),
    "noodles": ("noodle", "noodles", "ramen", "pho"),
    "buffet": ("buffet",),
    "takeout": ("takeout", "take-out", "take out", "carryout", "carry-out", "to go", "to-go"),
    "delivery": ("delivery", "deliver", "delivered"),
    "dining": ("dine", "dined", "dining"),
    "taste": ("taste", "tasted", "tasting", "tasty"),
    "flavor": ("flavor", "flavors", "flavorful"),
    "delicious": ("delicious", "yummy"),
    "bartender": ("bartender", "bartenders"),
    "hostess": ("hostess",),
    "cuisine": ("cuisine",),
    "cooked": ("cooked", "overcooked", "undercooked"),
    "wings": ("wings",),
    "ribs": ("ribs", "bbq", "barbecue", "brisket"),
    "seafood": ("seafood", "shrimp", "lobster", "calamari", "oysters", "scallops"),
    "sauce": ("sauce", "sauces", "gravy", "salsa"),
    "table": ("table", "seated"),
    "drinks": ("drinks", "cocktail", "cocktails"),
    "chicken": ("chicken",),
    "curry": ("curry", "tandoori", "naan", "paneer"),
    "dumplings": ("dumpling", "dumplings", "dim sum"),
    "gyro": ("gyro", "gyros", "falafel", "hummus"),
    "pancakes": ("pancake", "pancakes", "waffle", "waffles", "omelette", "omelet"),
    "pie": ("pie", "cheesecake", "cobbler", "strudel", "tiramisu"),
}

# Flattened named constant for documentation/inspection
RESTAURANT_KEYWORDS: tuple[str, ...] = tuple(
    kw for variants in RESTAURANT_KEYWORD_GROUPS.values() for kw in variants
)

# Obvious non-restaurant words/phrases to exclude
NON_RESTAURANT_KEYWORDS: tuple[str, ...] = (
    "barber",
    "barbershop",
    "salon",
    "haircut",
    "hairstylist",
    "shave",
    "shaving",
    "manicure",
    "pedicure",
    "nail salon",
    "waxing",
    "massage",
    "day spa",
    "dentist",
    "dental",
    "doctor",
    "clinic",
    "hospital",
    "urgent care",
    "pharmacy",
    "optometrist",
    "chiropractor",
    "veterinarian",
    "pet grooming",
    "pet store",
    "dog food",
    "cat food",
    "obedience classes",
    "kennel",
    "airport",
    "flight",
    "airline",
    "boarding pass",
    "baggage",
    "tsa",
    "gym",
    "fitness",
    "workout",
    "treadmill",
    "mechanic",
    "auto repair",
    "oil change",
    "tire",
    "dealership",
    "car wash",
    "car rental",
    "body shop",
    "repair shop",
    "hotel room",
    "front desk",
    "housekeeping",
    "bellhop",
    "motel",
    "apartment",
    "landlord",
    "leasing office",
    "tenant",
    "plumber",
    "electrician",
    "locksmith",
    "dry cleaner",
    "laundromat",
    "tailor",
    "tattoo",
    "piercing",
    "hardware",
    "home depot",
    "ace hardware",
    "true value",
    "lowe's",
    "furniture",
    "couch",
    "mattress",
    "window replaced",
    "windshield",
    "museum",
    "art gallery",
    "docent",
    "grocery store",
    "supermarket",
    "walmart",
    "costco",
    "best buy",
    "ikea",
    "bookstore",
    "post office",
    "dmv",
    "real estate",
    "storage unit",
    "moving company",
    "bank teller",
    "credit union",
    "bowling alley",
    "movie theater",
    "cinema",
)

# Delivery / takeout coverage keywords (named constant)
DELIVERY_KEYWORDS: tuple[str, ...] = (
    "deliver",
    "delivery",
    "takeout",
    "take-out",
    "take out",
    "to go",
    "driver",
    "courier",
    "doordash",
    "grubhub",
    "uber eats",
    "order online",
    "app",
)

# Contextual delivery/takeout regex built from DELIVERY_KEYWORDS so common false
# positives ("want to go back", "deliver to your table", "ordered an app [appetizer]")
# are NOT miscounted as delivery/takeout reviews.
_DELIVERY_EXACT_RE = re.compile(
    r"\b(?:"
    r"delivery|"
    r"takeout|"
    r"take-out|"
    r"take\s+out\s+(?:order|orders|food|menu|place|dinner|lunch|pizza|chinese|thai|indian|box|bag|window|counter|service)|"
    r"(?:for|get|got|getting|order(?:ed|ing)?|do|does|did|try|tried|love|great|good|bad)\s+take\s+out|"
    r"doordash|"
    r"grubhub|"
    r"uber\s*eats|"
    r"order(?:ed|ing)?\s+online|"
    r"online\s+order(?:ing|s)?|"
    r"courier|"
    r"delivery\s+driver|"
    r"to-go|"
    r"(?:order(?:ed|ing)?|food|meal|dinner|lunch|pizza|wings|box|bag|container|menu|items?|got|get|grab(?:bed)?)\s+to\s+go|"
    r"to\s+go\s+(?:order|orders|box|boxes|bag|bags|container|containers|menu|food|meal|counter|area)|"
    r"(?:phone|mobile|ordering)\s+app|"
    r"deliver(?:ed|s|ing)?\s+(?:to\s+(?:my|our|your|the)\s+(?:house|home|door|office|work|hotel|place)|in\s+\d+|fast|quick|quickly|late|cold|hot|within|on\s+time)"
    r")\b",
    re.IGNORECASE,
)

# Extra-strict delivery/takeout pattern for the 60-review human evaluation set so every
# delivery evaluation item unambiguously discusses delivery or takeout.
_EVAL_DELIVERY_RE = re.compile(
    r"\b(?:"
    r"delivery|"
    r"takeout|"
    r"take-out|"
    r"take\s+out\s+(?:order|food|menu|dinner|lunch|pizza|place|counter|service)|"
    r"doordash|"
    r"grubhub|"
    r"uber\s*eats|"
    r"order(?:ed|ing)?\s+online|"
    r"courier|"
    r"delivery\s+driver|"
    r"to-go|"
    r"(?:order(?:ed|ing)?|food|meal|dinner|lunch|pizza)\s+to\s+go|"
    r"to\s+go\s+(?:order|orders|food|box|bag)|"
    r"deliver(?:ed|s|ing)?\s+(?:to\s+(?:my|our|your|the)\s+(?:house|home|door|office|work|place)|in\s+\d+|late|cold|hot|fast|on\s+time)"
    r")\b",
    re.IGNORECASE,
)

# Compile regexes with word boundaries
_RESTAURANT_GROUP_REGEXES: list[tuple[str, re.Pattern[str]]] = [
    (
        group,
        re.compile(r"\b(?:" + "|".join(re.escape(v) for v in variants) + r")\b", re.IGNORECASE),
    )
    for group, variants in RESTAURANT_KEYWORD_GROUPS.items()
]
_NON_RESTAURANT_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in NON_RESTAURANT_KEYWORDS) + r")\b",
    re.IGNORECASE,
)

# PII detection patterns
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(
    r"(?:(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\b\d{3})[-.\s]?\d{3}[-.\s]?\d{4}\b|\b\d{3}[-.]\d{4}\b)"
)
URL_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|\b[A-Za-z0-9-]+\.(?:com|net|org|io|co|gov|edu|biz|us|uk)\b)",
    re.IGNORECASE,
)

# Heuristics to ensure to_label.csv includes sarcastic and mixed-sentiment reviews
SARCASM_PATTERNS = [
    re.compile(r"\b(?:yeah right|what a joke|thanks for nothing|so much for|great job|nice job|good luck)\b", re.I),
    re.compile(r"\b(?:if you enjoy|unless you like|unless you want|congratulations|wow just wow)\b", re.I),
    re.compile(r'"(?:food|service|fresh|manager|special|authentic|gourmet|restaurant)"', re.I),
]

MIXED_PATTERNS = [
    re.compile(r"\b(?:however|although|on the other hand|unfortunately|that said|even though)\b", re.I),
    re.compile(r"\b(?:food was (?:good|great|amazing|delicious|decent).{0,50}\bbut\b)", re.I),
    re.compile(r"\b(?:service was (?:good|great|friendly|nice).{0,50}\bbut\b)", re.I),
    re.compile(r"\b(?:loved? the .{1,40}\bbut\b)", re.I),
]

SIMULATED_BRANCHES = ["Downtown", "Midtown", "Westside"]


def clean_yelp_text(text: str) -> str:
    """Normalize Yelp's escaped newline/quote artifacts into clean readable text."""
    if not isinstance(text, str):
        return ""
    cleaned = text.replace("\\n", " ").replace('\\"', '"')
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def count_restaurant_keywords(text: str) -> int:
    return sum(1 for _, pattern in _RESTAURANT_GROUP_REGEXES if pattern.search(text))


def has_non_restaurant_word(text: str) -> bool:
    return bool(_NON_RESTAURANT_RE.search(text))


def is_strict_restaurant_review(text: str) -> bool:
    if has_non_restaurant_word(text):
        return False
    return count_restaurant_keywords(text) >= MIN_RESTAURANT_KEYWORDS


def is_delivery_review(text: str) -> bool:
    return bool(_DELIVERY_EXACT_RE.search(text))


def is_strong_delivery_review(text: str) -> bool:
    return bool(_EVAL_DELIVERY_RE.search(text))


def detect_pii(text: str) -> list[str]:
    hits: list[str] = []
    if EMAIL_RE.search(text):
        hits.append("email")
    if PHONE_RE.search(text):
        hits.append("phone")
    if URL_RE.search(text):
        hits.append("url")
    return hits


def word_count(text: str) -> int:
    return len(text.split())


def is_likely_sarcastic(text: str) -> bool:
    return any(p.search(text) for p in SARCASM_PATTERNS)


def is_likely_mixed(text: str) -> bool:
    return any(p.search(text) for p in MIXED_PATTERNS)


def stream_yelp_rows(limit: int) -> pd.DataFrame:
    print(f"[1/6] Streaming first {limit:,} rows from Yelp/yelp_review_full (train)...")
    ds = load_dataset("Yelp/yelp_review_full", split="train", streaming=True)
    rows = []
    for item in itertools.islice(ds, limit):
        rows.append(
            {
                "review": clean_yelp_text(item["text"]),
                "rating": int(item["label"]) + 1,
            }
        )
    df = pd.DataFrame(rows)
    out_path = DATA_DIR / "yelp_slice.csv"
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"      Saved {len(df):,} rows to {out_path}")
    print(f"      Star distribution in raw slice: {df['rating'].value_counts().sort_index().to_dict()}")
    return df


def filter_clean_restaurants(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df["word_count"] = df["review"].apply(word_count)

    before_short = len(df)
    df = df[df["word_count"] >= MIN_WORDS].copy()
    print(f"[2/6] Short-review filter (<{MIN_WORDS} words): {before_short:,} -> {len(df):,} (removed {before_short - len(df):,})")

    # Tightened restaurant filter: >= 2 distinct restaurant keywords AND no non-restaurant words
    before_rest = len(df)
    non_rest_mask = df["review"].apply(has_non_restaurant_word)
    kw_counts = df["review"].apply(count_restaurant_keywords)
    n_non_rest = int(non_rest_mask.sum())
    n_few_kw = int((~non_rest_mask & (kw_counts < MIN_RESTAURANT_KEYWORDS)).sum())
    df = df[~non_rest_mask & (kw_counts >= MIN_RESTAURANT_KEYWORDS)].copy()
    removed_rest = before_rest - len(df)
    print(
        f"      Tightened restaurant filter (>={MIN_RESTAURANT_KEYWORDS} distinct keywords & no non-restaurant terms): "
        f"{before_rest:,} -> {len(df):,} (removed {removed_rest:,}: {n_non_rest:,} non-restaurant term hits, "
        f"{n_few_kw:,} fewer than {MIN_RESTAURANT_KEYWORDS} restaurant keywords)"
    )

    # PII scan
    pii_hits = df["review"].apply(detect_pii)
    has_pii = pii_hits.apply(bool)
    n_email = int(pii_hits.apply(lambda h: "email" in h).sum())
    n_phone = int(pii_hits.apply(lambda h: "phone" in h).sum())
    n_url = int(pii_hits.apply(lambda h: "url" in h).sum())
    n_pii_total = int(has_pii.sum())
    df = df[~has_pii].copy()
    print(
        f"      PII scan: {len(df) + n_pii_total:,} -> {len(df):,} "
        f"(removed {n_pii_total:,}: email={n_email}, phone={n_phone}, url={n_url})"
    )

    # Deduplicate exact review text if any duplicates exist in the slice
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["review"]).copy()
    if len(df) != before_dedup:
        print(f"      Deduplicated exact text matches: {before_dedup:,} -> {len(df):,}")

    df["is_delivery"] = df["review"].apply(is_delivery_review)
    df["is_strong_delivery"] = df["review"].apply(is_strong_delivery_review)
    n_deliv_all = int(df["is_delivery"].sum())
    n_deliv_strong = int(df["is_strong_delivery"].sum())
    print(
        f"      Clean restaurant pool: {len(df):,} total | "
        f"delivery/takeout matches={n_deliv_all:,} (strong non-'app' delivery/takeout={n_deliv_strong:,})"
    )
    return df


def can_fill_sample(clean_df: pd.DataFrame) -> bool:
    normal_df = clean_df[clean_df["word_count"] <= LONG_WORD_THRESHOLD]
    long_df = clean_df[clean_df["word_count"] > LONG_WORD_THRESHOLD]
    long_per_star = TARGET_LONG // 5
    normal_per_star = (TARGET_TOTAL - TARGET_LONG) // 5
    for star in [1, 2, 3, 4, 5]:
        if len(normal_df[normal_df["rating"] == star]) < normal_per_star:
            return False
        if len(long_df[long_df["rating"] == star]) < long_per_star:
            return False
    # Check >= 150 strong delivery/takeout reviews available in normal pool
    if int(normal_df["is_strong_delivery"].sum()) < MIN_DELIVERY_IN_SAMPLE:
        return False
    return True


def build_reviews_sample(clean_df: pd.DataFrame, v1_valid_reviews: set[str]) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    normal_df = clean_df[clean_df["word_count"] <= LONG_WORD_THRESHOLD].copy()
    long_df = clean_df[clean_df["word_count"] > LONG_WORD_THRESHOLD].copy()
    print(
        f"      Length split: {len(normal_df):,} normal (<={LONG_WORD_THRESHOLD} words), "
        f"{len(long_df):,} long (>{LONG_WORD_THRESHOLD} words)"
    )

    long_per_star = TARGET_LONG // 5  # 4 per star -> 20 total
    normal_per_star = (TARGET_TOTAL - TARGET_LONG) // 5  # 396 per star -> 1,980 total
    # Target at least ~180 strong delivery reviews across stars (36 per star) so total >= 150 comfortably
    target_delivery_per_star = 36

    sampled_parts: list[pd.DataFrame] = []

    for star in [1, 2, 3, 4, 5]:
        # 1. Pick 4 long reviews (>=500 words preferred)
        star_long = long_df[long_df["rating"] == star]
        very_long = star_long[star_long["word_count"] >= 500]
        if len(very_long) >= long_per_star:
            chosen_long = very_long.sample(n=long_per_star, random_state=SEED + star)
        else:
            chosen_long = star_long.sample(n=min(long_per_star, len(star_long)), random_state=SEED + star)
        sampled_parts.append(chosen_long)

        # 2. Pick normal reviews: prioritize surviving valid v1 reviews first so v1 IDs stay intact,
        #    then ensure strong delivery/takeout quota, then fill remaining randomly.
        star_normal = normal_df[normal_df["rating"] == star]
        chosen_idx: list[int] = []

        # 2a. Keep valid v1 reviews for this star
        v1_star = star_normal[star_normal["review"].isin(v1_valid_reviews)]
        if len(v1_star) > 0:
            take_v1 = v1_star.head(normal_per_star)
            chosen_idx.extend(take_v1.index.tolist())

        # 2b. Ensure strong delivery/takeout quota for this star
        already_deliv = int(star_normal.loc[chosen_idx, "is_strong_delivery"].sum()) if chosen_idx else 0
        need_deliv = max(0, target_delivery_per_star - already_deliv)
        if need_deliv > 0:
            avail_deliv = star_normal[(~star_normal.index.isin(chosen_idx)) & star_normal["is_strong_delivery"]]
            take_deliv = min(need_deliv, len(avail_deliv), normal_per_star - len(chosen_idx))
            if take_deliv > 0:
                chosen_idx.extend(
                    avail_deliv.sample(n=take_deliv, random_state=SEED + 50 + star).index.tolist()
                )

        # 2c. Fill remaining normal slots for this star
        remaining = normal_per_star - len(chosen_idx)
        if remaining > 0:
            avail_rest = star_normal[~star_normal.index.isin(chosen_idx)]
            chosen_idx.extend(
                avail_rest.sample(n=min(remaining, len(avail_rest)), random_state=SEED + 100 + star).index.tolist()
            )

        sampled_parts.append(star_normal.loc[chosen_idx])

    sample_df = pd.concat(sampled_parts, ignore_index=True)
    sample_df = sample_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    # Add SIMULATED date (spread over 12 months) and branch (3 made-up branches)
    start_date = date(2025, 1, 1)
    day_offsets = rng.integers(0, 365, size=len(sample_df))
    sample_df["date"] = [(start_date + timedelta(days=int(d))).isoformat() for d in day_offsets]
    sample_df["branch"] = rng.choice(SIMULATED_BRANCHES, size=len(sample_df))

    n_long_final = int((sample_df["word_count"] > LONG_WORD_THRESHOLD).sum())
    n_500_final = int((sample_df["word_count"] >= 500).sum())
    n_deliv_final = int(sample_df["is_delivery"].sum())
    n_strong_deliv_final = int(sample_df["is_strong_delivery"].sum())

    export_df = sample_df[["review", "rating", "date", "branch"]].copy()
    out_path = DATA_DIR / "reviews_sample.csv"
    export_df.to_csv(out_path, index=False, encoding="utf-8")

    print(f"[3/6] Saved {len(export_df):,} rows to {out_path}")
    print(f"      Star distribution in reviews_sample.csv: {export_df['rating'].value_counts().sort_index().to_dict()}")
    print(f"      Long reviews kept (>400 words): {n_long_final} (of which >=500 words: {n_500_final})")
    print(
        f"      Delivery/takeout reviews in sample: {n_deliv_final} "
        f"(strong non-'app' delivery/takeout: {n_strong_deliv_final}; target >= {MIN_DELIVERY_IN_SAMPLE})"
    )
    print(f"      SIMULATED columns added: date (2025-01-01..2025-12-31), branch ({SIMULATED_BRANCHES})")
    return sample_df


def build_demo_150(sample_df: pd.DataFrame) -> None:
    """Create a 150-row demo subset (balanced 30 per star) from reviews_sample.csv
    with its SIMULATED date and branch columns so the UI demo finishes in ~1 minute on CPU.
    """
    base_df = sample_df[["review", "rating", "date", "branch"]].copy()
    per_star = DEMO_ROWS // 5
    parts = [
        base_df[base_df["rating"] == star].sample(
            n=min(per_star, int((base_df["rating"] == star).sum())),
            random_state=SEED + 700 + star,
        )
        for star in [1, 2, 3, 4, 5]
    ]
    demo_df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=SEED + 750).reset_index(drop=True)
    out_path = DATA_DIR / "demo_150.csv"
    demo_df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"      Saved {len(demo_df):,} rows to {out_path} (balanced demo file with SIMULATED date/branch)")


def build_stress_5000(sample_df: pd.DataFrame) -> None:
    base_df = sample_df[["review", "rating", "date", "branch"]].copy()
    stress_df = base_df.sample(n=STRESS_ROWS, replace=True, random_state=SEED).reset_index(drop=True)
    out_path = DATA_DIR / "stress_5000.csv"
    stress_df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"[4/6] Saved {len(stress_df):,} rows to {out_path}")


def build_roman_urdu_placeholder() -> None:
    out_path = DATA_DIR / "roman_urdu_placeholder.csv"
    # Preserve user content if they already added rows; otherwise create header-only
    if out_path.exists():
        existing = pd.read_csv(out_path)
        if len(existing) > 0:
            print(f"[5/6] Kept existing {out_path} ({len(existing)} user rows)")
            return
    placeholder_df = pd.DataFrame(columns=["review", "true_sentiment"])
    placeholder_df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"[5/6] Created header-only {out_path} with columns: {list(placeholder_df.columns)}")


def build_to_label(sample_df: pd.DataFrame) -> None:
    """Rebuild 60-row hand-labeling file with stars HIDDEN, empty label columns,
    8-10 delivery/takeout reviews, 12-15 mixed/3-star neutral candidates, zero
    non-restaurant reviews, and preserved v1 IDs whenever possible.
    """
    pool = sample_df[sample_df["word_count"] <= 250].copy()
    pool["is_sarcastic"] = pool["review"].apply(is_likely_sarcastic)
    pool["is_mixed"] = pool["review"].apply(is_likely_mixed)
    pool_by_text = {row["review"]: row for _, row in pool.iterrows()}

    # Load v1 if present so surviving valid restaurant reviews keep their exact Rxxx IDs
    slot_rows: dict[str, pd.Series] = {}
    v1_texts: set[str] = set()
    v1_dropped_ids: list[str] = []

    if TO_LABEL_V1_PATH.exists():
        v1_df = pd.read_csv(TO_LABEL_V1_PATH, keep_default_na=False)
        v1_texts = set(v1_df["review"].tolist())
        for _, v1_row in v1_df.iterrows():
            rid = v1_row["review_id"]
            text = v1_row["review"]
            if text in pool_by_text and is_strict_restaurant_review(text):
                slot_rows[rid] = pool_by_text[text]
            else:
                v1_dropped_ids.append(rid)

    all_ids = [f"R{i:03d}" for i in range(1, TO_LABEL_ROWS + 1)]
    open_ids = [rid for rid in all_ids if rid not in slot_rows]

    # Check how many delivery/takeout reviews are already kept from v1
    kept_deliv = sum(1 for r in slot_rows.values() if r["is_strong_delivery"])
    need_deliv = max(0, TARGET_TO_LABEL_DELIVERY - kept_deliv)

    # If open_ids < need_deliv, free up a few excess non-delivery, non-3-star, non-sarcastic v1 slots
    if len(open_ids) < need_deliv:
        shortfall = need_deliv - len(open_ids)
        removable = [
            rid
            for rid, r in sorted(slot_rows.items())
            if (not r["is_strong_delivery"]) and (r["rating"] in (1, 5)) and (not r["is_sarcastic"])
        ]
        for rid in removable[:shortfall]:
            del slot_rows[rid]
            open_ids.append(rid)
        open_ids.sort()

    used_texts = {r["review"] for r in slot_rows.values()}

    def pick_candidates(mask: pd.Series, n: int, seed_offset: int) -> list[pd.Series]:
        avail = pool[mask & (~pool["review"].isin(used_texts))]
        take = min(n, len(avail))
        if take <= 0:
            return []
        picked = avail.sample(n=take, random_state=SEED + seed_offset)
        rows = [row for _, row in picked.iterrows()]
        for row in rows:
            used_texts.add(row["review"])
        return rows

    replacements: list[pd.Series] = []

    # 1. Fill delivery/takeout slots (balanced across ratings 1..5 so delivery covers pos/neg/neutral)
    if need_deliv > 0:
        deliv_stars_cycle = [1, 2, 3, 4, 5, 1, 3, 2, 5, 4]
        for idx in range(need_deliv):
            target_star = deliv_stars_cycle[idx % len(deliv_stars_cycle)]
            got = pick_candidates(pool["is_strong_delivery"] & (pool["rating"] == target_star), 1, 300 + idx)
            if not got:
                got = pick_candidates(pool["is_strong_delivery"], 1, 350 + idx)
            replacements.extend(got)

    # 2. Ensure 12 to 15 three-star/mixed neutral candidates overall
    current_3star = sum(1 for r in list(slot_rows.values()) + replacements if r["rating"] == 3)
    slots_left = len(open_ids) - len(replacements)
    if current_3star < 14 and slots_left > 0:
        need_3 = min(14 - current_3star, slots_left)
        replacements.extend(pick_candidates((pool["rating"] == 3) & (~pool["is_strong_delivery"]), need_3, 400))

    # 3. Fill any remaining open slots balanced across underrepresented stars
    slots_left = len(open_ids) - len(replacements)
    if slots_left > 0:
        counts = {s: sum(1 for r in list(slot_rows.values()) + replacements if r["rating"] == s) for s in [1, 2, 3, 4, 5]}
        for step in range(slots_left):
            # Pick the star with fewest reviews so far (preferring 1,2,4,5 if 3-star already in 12-15 range)
            star_order = sorted([1, 2, 3, 4, 5], key=lambda s: (counts[s] + (10 if s == 3 and counts[3] >= 15 else 0), s))
            chosen_star = star_order[0]
            got = pick_candidates((pool["rating"] == chosen_star) & (~pool["is_strong_delivery"]), 1, 450 + step)
            if not got:
                got = pick_candidates(~pool["is_strong_delivery"], 1, 490 + step)
            if got:
                replacements.extend(got)
                counts[int(got[0]["rating"])] += 1

    # Shuffle replacements deterministically before assigning to open_ids
    rng = np.random.default_rng(SEED + 600)
    rng.shuffle(replacements)
    for rid, row in zip(open_ids, replacements):
        slot_rows[rid] = row

    # Assemble final table in R001..R060 order
    ordered_rows = [slot_rows[rid] for rid in all_ids]
    out_df = pd.DataFrame(
        {
            "review_id": all_ids,
            "review": [r["review"] for r in ordered_rows],
            "true_sentiment": ["" for _ in all_ids],
            "true_themes": ["" for _ in all_ids],
        }
    )
    out_path = DATA_DIR / "to_label.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8")

    # Compute composition stats (NOT saved to file)
    ratings = pd.Series([int(r["rating"]) for r in ordered_rows]).value_counts().sort_index().to_dict()
    n_deliv = sum(1 for r in ordered_rows if r["is_strong_delivery"])
    n_deliv_any = sum(1 for r in ordered_rows if r["is_delivery"])
    n_sarc = sum(1 for r in ordered_rows if r["is_sarcastic"])
    n_mixed = sum(1 for r in ordered_rows if r["is_mixed"])
    n_non_rest = sum(1 for r in ordered_rows if not is_strict_restaurant_review(r["review"]))

    kept_ids = [rid for rid in all_ids if slot_rows[rid]["review"] in v1_texts]
    new_ids = [rid for rid in all_ids if slot_rows[rid]["review"] not in v1_texts]

    print(f"[6/6] Saved {len(out_df):,} rows to {out_path} (star ratings HIDDEN, label columns EMPTY)")
    print(
        f"      Internal composition (not saved): stars={ratings}, "
        f"delivery/takeout={n_deliv} (any delivery kw={n_deliv_any}), "
        f"sarcastic_cues={n_sarc}, mixed_cues={n_mixed}, non_restaurant_hits={n_non_rest}"
    )
    if TO_LABEL_V1_PATH.exists():
        print(f"      Compared with {TO_LABEL_V1_PATH}:")
        print(f"        Kept unchanged from v1 ({len(kept_ids)}): {', '.join(kept_ids)}")
        print(f"        NEW IDs to label ({len(new_ids)}): {', '.join(new_ids)}")
        print(f"        v1 IDs dropped by tightened filter ({len(v1_dropped_ids)}): {', '.join(v1_dropped_ids)}")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Identify valid v1 reviews so we try to keep them in reviews_sample.csv too
    v1_valid_reviews: set[str] = set()
    if TO_LABEL_V1_PATH.exists():
        v1_df = pd.read_csv(TO_LABEL_V1_PATH, keep_default_na=False)
        v1_valid_reviews = {
            text for text in v1_df["review"].tolist() if is_strict_restaurant_review(text)
        }

    # Stream 20,000 rows first; expand in 20,000-row steps up to 60,000 if needed
    clean_df: pd.DataFrame | None = None
    used_limit = INITIAL_STREAM_LIMIT
    for limit in range(INITIAL_STREAM_LIMIT, MAX_STREAM_LIMIT + 1, STREAM_STEP):
        used_limit = limit
        raw_df = stream_yelp_rows(limit)
        clean_df = filter_clean_restaurants(raw_df)
        if can_fill_sample(clean_df):
            if limit > INITIAL_STREAM_LIMIT:
                print(f"      Expanded stream to {limit:,} rows to meet balanced sample & delivery coverage.")
            break
        if limit < MAX_STREAM_LIMIT:
            print(
                f"      20k/{limit:,} rows not enough for balanced 2,000 sample + >= {MIN_DELIVERY_IN_SAMPLE} "
                f"delivery/takeout reviews; streaming up to {limit + STREAM_STEP:,} rows..."
            )

    assert clean_df is not None
    n_strong_deliv = int(clean_df[clean_df["word_count"] <= LONG_WORD_THRESHOLD]["is_strong_delivery"].sum())
    if n_strong_deliv < MIN_DELIVERY_IN_SAMPLE:
        print(
            f"\nSTOP: Even after streaming {used_limit:,} rows, only {n_strong_deliv} strong delivery/takeout "
            f"restaurant reviews were found (target >= {MIN_DELIVERY_IN_SAMPLE}). Asking user how to proceed."
        )
        sys.exit(2)

    sample_df = build_reviews_sample(clean_df, v1_valid_reviews)
    build_demo_150(sample_df)
    build_stress_5000(sample_df)
    build_roman_urdu_placeholder()
    build_to_label(sample_df)
    print("\nData build complete.")


if __name__ == "__main__":
    main()

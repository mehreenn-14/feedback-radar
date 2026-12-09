"""Step 3: Multi-label theme tagging via dense sentence embeddings (all-MiniLM-L6-v2).

Supports two methods selected via the `METHOD` constant (default: "sentence_level"):
  - "whole_review": embed the entire review and compare to each theme description
    using THEME_SIMILARITY_THRESHOLD (0.35).
  - "sentence_level": split each review into sentences with a lightweight rule-based
    splitter, embed sentences in batches (with an in-memory cache), and assign a theme
    if ANY sentence matches:
      * Standard themes: similarity >= SENTENCE_SIMILARITY_THRESHOLD (0.45).
      * Delivery & Takeout (hybrid): sentence must match DELIVERY_KEYWORDS (contextual
        matcher) AND similarity >= DELIVERY_HYBRID_THRESHOLD (0.15).
      * Wait Time: masks "wait staff", "waiter", "waitress", "waiters", "waitresses"
        to "staff" before scoring against the wait time theme so staff terms do not
        trigger wait time.
"""

from __future__ import annotations

import re
import time
from typing import Callable

import numpy as np
from sentence_transformers import SentenceTransformer

from .sentiment import format_eta

THEME_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Active theme-tagging method used by app.py ("sentence_level" or "whole_review")
METHOD = "sentence_level"
VALID_METHODS = ("whole_review", "sentence_level")

# Upfront / unlabeled-data thresholds (NEVER tuned on data/to_label.csv):
# - THEME_SIMILARITY_THRESHOLD = 0.35 for whole_review.
# - SENTENCE_SIMILARITY_THRESHOLD = 0.45 for sentence_level standard themes.
# - DELIVERY_HYBRID_THRESHOLD = 0.15 for sentence_level hybrid delivery (chosen from
#   unlabeled reviews_sample.csv: retains 217 of 233 contextual-keyword delivery reviews
#   while filtering out the 16 lowest-similarity incidental mentions like "to-go cup").
THEME_SIMILARITY_THRESHOLD = 0.35
SENTENCE_SIMILARITY_THRESHOLD = 0.45
DELIVERY_HYBRID_THRESHOLD = 0.15

DEFAULT_BATCH_SIZE = 64
SENTENCE_BATCH_SIZE = 128
MAX_SENTENCE_CACHE_SIZE = 50_000

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_ALPHA_RE = re.compile(r"[A-Za-z]")

# Shared delivery / takeout keywords & contextual matcher (reused by build_data.py)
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

# Wait-time masking words: prevent staff titles containing "wait" from triggering Wait Time
WAIT_TIME_MASK_WORDS: tuple[str, ...] = (
    "wait staff",
    "waiter",
    "waitress",
    "waiters",
    "waitresses",
)
_WAIT_TIME_MASK_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in sorted(WAIT_TIME_MASK_WORDS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

# Calibrated theme anchor descriptions (refined after inspecting 30 unlabeled reviews from
# reviews_sample.csv; never inspected to_label.csv)
THEME_DEFINITIONS: dict[str, str] = {
    "food quality": (
        "The restaurant food quality, taste, flavor, freshness, portion size, "
        "delicious or bland and overcooked dishes."
    ),
    "delivery": (
        "Restaurant food delivery, takeout, to-go order, carryout, delivery driver, "
        "packaging, and online ordering."
    ),
    "price": (
        "Restaurant prices, cost, bill, expensive or overpriced menu, cheap affordable "
        "food, and value for money."
    ),
    "staff": (
        "Waiter, waitress, server, and restaurant service quality: friendly, polite, "
        "attentive, or rude and unhelpful staff."
    ),
    "cleanliness": (
        "Restaurant cleanliness, dirty tables, filthy bathrooms, hygiene, sanitary "
        "conditions, bugs, or clean dining room."
    ),
    "order accuracy": (
        "Wrong item brought out, missing items, forgot part of the order, mixed up "
        "orders, incorrect substitution, or order mistake."
    ),
    "wait time": (
        "Restaurant wait time, slow service, waiting forever for a table or food, "
        "long line, or quick prompt seating."
    ),
}

THEME_NAMES: list[str] = list(THEME_DEFINITIONS.keys())

# Cached model + pre-encoded normalized theme embeddings (loaded ONCE at startup)
_THEME_CACHE: tuple[SentenceTransformer, np.ndarray] | None = None
# In-memory cache of normalized sentence embeddings (bounded to keep free-CPU RAM low)
_SENTENCE_EMB_CACHE: dict[str, np.ndarray] = {}


def is_delivery_review(text: str) -> bool:
    """Contextual delivery/takeout keyword matcher shared between build_data.py and themes.py."""
    return bool(_DELIVERY_EXACT_RE.search(str(text)))


def mask_wait_staff_words(text: str) -> str:
    """Replace wait staff/waiter/waitress terms with 'staff' for wait-time scoring only."""
    return re.sub(r"\s+", " ", _WAIT_TIME_MASK_RE.sub("staff", str(text))).strip()


def split_sentences(text: str) -> list[str]:
    """Lightweight rule-based sentence splitter (no heavy NLP model)."""
    clean = " ".join(str(text).split())
    if not clean:
        return []
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(clean) if p.strip()]
    sents = [p for p in parts if len(p) >= 4 and len(_ALPHA_RE.findall(p)) >= 2]
    return sents if sents else [clean]


def clear_sentence_cache() -> None:
    """Clear the in-memory sentence embedding cache (useful for cold timing benchmarks)."""
    _SENTENCE_EMB_CACHE.clear()


def get_default_threshold(method: str = METHOD) -> float:
    if method == "sentence_level":
        return SENTENCE_SIMILARITY_THRESHOLD
    if method == "whole_review":
        return THEME_SIMILARITY_THRESHOLD
    raise ValueError(f"Unknown theme method '{method}'. Expected one of {VALID_METHODS}.")


def load_theme_model() -> tuple[SentenceTransformer, np.ndarray]:
    """Load all-MiniLM-L6-v2 on CPU once and pre-embed the 7 theme descriptions."""
    global _THEME_CACHE
    if _THEME_CACHE is None:
        model = SentenceTransformer(THEME_MODEL_NAME, device="cpu")
        descriptions = [THEME_DEFINITIONS[name] for name in THEME_NAMES]
        theme_embs = model.encode(
            descriptions,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        _THEME_CACHE = (model, theme_embs)
    return _THEME_CACHE


def _encode_texts_batched(
    model: SentenceTransformer,
    texts: list[str],
    batch_size: int,
    char_cap: int,
    progress_label: str,
    progress_cb: Callable[[float, str], None] | None = None,
) -> np.ndarray:
    """Encode strings in length-sorted batches with ETA reporting and return in original order."""
    total = len(texts)
    dim_fn = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    dim = int(dim_fn())
    if total == 0:
        return np.zeros((0, dim), dtype=np.float32)

    order = sorted(range(total), key=lambda i: min(len(texts[i]), char_cap))
    work_weights = [float(max(15, min(len(texts[i]), char_cap))) ** 1.15 for i in order]
    total_work = sum(work_weights)
    work_done = 0.0

    embs = np.zeros((total, dim), dtype=np.float32)
    t_start = time.perf_counter()

    for start in range(0, total, batch_size):
        batch_indices = order[start : start + batch_size]
        batch = [texts[i] for i in batch_indices]
        batch_embs = model.encode(
            batch,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        embs[batch_indices] = batch_embs

        work_done += sum(work_weights[start : start + batch_size])
        if progress_cb is not None:
            done = min(start + batch_size, total)
            elapsed = time.perf_counter() - t_start
            if done >= total:
                eta_str = ""
            elif start == 0 or work_done <= 0:
                eta_str = " — estimating time left..."
            else:
                eta = elapsed * max(0.0, total_work - work_done) / work_done
                eta_str = f" — {format_eta(eta)}"
            progress_cb(done / total, f"{progress_label} ({done:,}/{total:,}){eta_str}")

    return embs


def _get_or_encode_sentences(
    model: SentenceTransformer,
    unique_sents: list[str],
    batch_size: int,
    use_cache: bool,
    progress_label: str,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, np.ndarray]:
    if use_cache:
        to_encode = [s for s in unique_sents if s not in _SENTENCE_EMB_CACHE]
    else:
        to_encode = unique_sents

    if to_encode:
        new_embs = _encode_texts_batched(
            model,
            to_encode,
            batch_size=batch_size,
            char_cap=512,
            progress_label=progress_label,
            progress_cb=progress_cb,
        )
        if use_cache:
            if len(_SENTENCE_EMB_CACHE) + len(to_encode) > MAX_SENTENCE_CACHE_SIZE:
                _SENTENCE_EMB_CACHE.clear()
            for s, emb in zip(to_encode, new_embs):
                _SENTENCE_EMB_CACHE[s] = emb
            return _SENTENCE_EMB_CACHE
        return dict(zip(to_encode, new_embs))

    if progress_cb is not None:
        progress_cb(1.0, f"{progress_label} ({len(unique_sents):,}/{len(unique_sents):,} cached)")
    return _SENTENCE_EMB_CACHE


def predict_themes_detailed(
    texts: list[str],
    threshold: float | None = None,
    method: str = METHOD,
    delivery_threshold: float = DELIVERY_HYBRID_THRESHOLD,
    batch_size: int | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    use_cache: bool = True,
) -> tuple[list[list[str]], np.ndarray, list[dict[str, str]]]:
    """Run theme tagging and return (assigned_themes, similarity_matrix, best_sentences).

    - `whole_review`: embeds each full review; assigns themes >= threshold (default 0.35).
    - `sentence_level`: embeds sentences in batches (cached);
        * standard themes: max sentence similarity >= threshold (default 0.45),
        * `delivery` (hybrid): sentence matches `is_delivery_review` AND similarity >= delivery_threshold (0.15),
        * `wait time`: masks wait staff/waiter/waitress terms to 'staff' before scoring wait time.
    """
    if method not in VALID_METHODS:
        raise ValueError(f"Unknown theme method '{method}'. Expected one of {VALID_METHODS}.")

    eff_threshold = get_default_threshold(method) if threshold is None else threshold
    n_reviews = len(texts)
    n_themes = len(THEME_NAMES)

    if n_reviews == 0:
        return [], np.zeros((0, n_themes), dtype=np.float32), []

    model, theme_embs = load_theme_model()
    deliv_col = THEME_NAMES.index("delivery")
    wait_col = THEME_NAMES.index("wait time")

    if method == "whole_review":
        bs = DEFAULT_BATCH_SIZE if batch_size is None else batch_size
        review_embs = _encode_texts_batched(
            model,
            texts,
            batch_size=bs,
            char_cap=1280,
            progress_label="Detecting themes (reviews)",
            progress_cb=progress_cb,
        )
        sim_matrix = np.matmul(review_embs, theme_embs.T)
        best_sentences = [{t: texts[i] for t in THEME_NAMES} for i in range(n_reviews)]

        assigned: list[list[str]] = []
        for row in sim_matrix:
            matched = [THEME_NAMES[i] for i in np.argsort(-row) if float(row[i]) >= eff_threshold]
            assigned.append(matched)
        return assigned, sim_matrix, best_sentences

    # --- sentence_level method ---
    bs = SENTENCE_BATCH_SIZE if batch_size is None else batch_size
    all_sents: list[str] = []
    review_slices: list[tuple[int, int]] = []
    for text in texts:
        sents = split_sentences(text)
        start = len(all_sents)
        all_sents.extend(sents)
        review_slices.append((start, len(all_sents)))

    unique_sents = list(dict.fromkeys(all_sents))
    # Identify sentences needing wait-staff masking (only ~2% of sentences)
    wait_masked_map: dict[str, str] = {}
    for s in unique_sents:
        if _WAIT_TIME_MASK_RE.search(s):
            wait_masked_map[s] = mask_wait_staff_words(s)

    # Encode both original unique sentences and any distinct masked versions in ONE pass
    all_to_encode = list(dict.fromkeys(unique_sents + list(wait_masked_map.values())))
    emb_lookup = _get_or_encode_sentences(
        model,
        all_to_encode,
        batch_size=bs,
        use_cache=use_cache,
        progress_label="Detecting themes (sentences)",
        progress_cb=progress_cb,
    )

    unique_embs = np.vstack([emb_lookup[s] for s in unique_sents])
    unique_sims = np.matmul(unique_embs, theme_embs.T)

    # Override wait_time column for sentences containing wait staff/waiter/waitress terms
    if wait_masked_map:
        masked_keys = list(wait_masked_map.keys())
        masked_embs = np.vstack([emb_lookup[wait_masked_map[s]] for s in masked_keys])
        masked_wait_sims = np.matmul(masked_embs, theme_embs[wait_col])
        sent_to_uid_tmp = {s: idx for idx, s in enumerate(unique_sents)}
        for s, w_sim in zip(masked_keys, masked_wait_sims):
            unique_sims[sent_to_uid_tmp[s], wait_col] = w_sim

    # Hybrid delivery gate: zero out delivery similarity for sentences without a delivery keyword
    deliv_kw_flags = np.array([is_delivery_review(s) for s in unique_sents], dtype=bool)
    unique_sims[~deliv_kw_flags, deliv_col] = -1.0

    sent_to_uid = {s: idx for idx, s in enumerate(unique_sents)}
    sim_matrix = np.zeros((n_reviews, n_themes), dtype=np.float32)
    best_sentences = []
    theme_cols = np.arange(n_themes)

    for r_i, (s_start, s_end) in enumerate(review_slices):
        if s_start == s_end:
            best_sentences.append({t: "" for t in THEME_NAMES})
            continue
        r_sents = all_sents[s_start:s_end]
        uids = [sent_to_uid[s] for s in r_sents]
        block = unique_sims[uids]
        best_rel = np.argmax(block, axis=0)
        sim_matrix[r_i] = block[best_rel, theme_cols]
        best_sentences.append(
            {
                THEME_NAMES[t_idx]: (
                    "" if (t_idx == deliv_col and float(sim_matrix[r_i, deliv_col]) < 0.0)
                    else r_sents[int(best_rel[t_idx])]
                )
                for t_idx in range(n_themes)
            }
        )

    # Per-theme thresholds: hybrid delivery uses delivery_threshold; all others use eff_threshold
    theme_thresholds = np.full(n_themes, eff_threshold, dtype=np.float32)
    theme_thresholds[deliv_col] = delivery_threshold

    assigned = []
    for row in sim_matrix:
        matched = [
            THEME_NAMES[i]
            for i in np.argsort(-row)
            if float(row[i]) >= float(theme_thresholds[i])
        ]
        assigned.append(matched)

    return assigned, sim_matrix, best_sentences


def predict_themes(
    texts: list[str],
    threshold: float | None = None,
    method: str = METHOD,
    delivery_threshold: float = DELIVERY_HYBRID_THRESHOLD,
    batch_size: int | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    return_scores: bool = False,
    use_cache: bool = True,
) -> tuple[list[list[str]], np.ndarray | None]:
    """Assign all themes whose similarity meets or exceeds the threshold.

    Uses `METHOD` ("sentence_level" by default) unless overridden.
    """
    assigned, sim_matrix, _ = predict_themes_detailed(
        texts,
        threshold=threshold,
        method=method,
        delivery_threshold=delivery_threshold,
        batch_size=batch_size,
        progress_cb=progress_cb,
        use_cache=use_cache,
    )
    return assigned, (sim_matrix if return_scores else None)

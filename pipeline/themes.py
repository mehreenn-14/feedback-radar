"""Step 3: Multi-label theme tagging via dense sentence embeddings (all-MiniLM-L6-v2).

Supports two methods selected via the `METHOD` constant (default: "sentence_level"):
  - "whole_review": embed the entire review and compare to each theme description
    using THEME_SIMILARITY_THRESHOLD (0.35).
  - "sentence_level": split each review into sentences with a lightweight rule-based
    splitter, embed sentences in batches (with an in-memory cache), and assign a theme
    if ANY sentence has similarity >= SENTENCE_SIMILARITY_THRESHOLD (0.45).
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

# Upfront documented thresholds (NOT tuned on the 60 hand-labeled reviews in to_label.csv):
# - THEME_SIMILARITY_THRESHOLD = 0.35 for whole_review.
# - SENTENCE_SIMILARITY_THRESHOLD = 0.45 for sentence_level, chosen up front from unlabeled
#   reviews_sample.csv because max-over-sentences (~9.5 sentences/review) raises baseline
#   similarity relative to a single whole-review vector (0.40 over-triggered broad themes;
#   0.50 cut delivery and order accuracy too sharply; 0.45 balanced precision and coverage).
THEME_SIMILARITY_THRESHOLD = 0.35
SENTENCE_SIMILARITY_THRESHOLD = 0.45

DEFAULT_BATCH_SIZE = 64
SENTENCE_BATCH_SIZE = 128
MAX_SENTENCE_CACHE_SIZE = 50_000

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_ALPHA_RE = re.compile(r"[A-Za-z]")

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


def predict_themes_detailed(
    texts: list[str],
    threshold: float | None = None,
    method: str = METHOD,
    batch_size: int | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    use_cache: bool = True,
) -> tuple[list[list[str]], np.ndarray, list[dict[str, str]]]:
    """Run theme tagging and return (assigned_themes, similarity_matrix, best_sentences).

    - For `whole_review`: `best_sentences[i][theme]` is the full review text.
    - For `sentence_level`: `best_sentences[i][theme]` is the single sentence in review `i`
      with the highest cosine similarity to `theme`.
    """
    if method not in VALID_METHODS:
        raise ValueError(f"Unknown theme method '{method}'. Expected one of {VALID_METHODS}.")

    eff_threshold = get_default_threshold(method) if threshold is None else threshold
    n_reviews = len(texts)
    n_themes = len(THEME_NAMES)

    if n_reviews == 0:
        return [], np.zeros((0, n_themes), dtype=np.float32), []

    model, theme_embs = load_theme_model()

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
    else:
        bs = SENTENCE_BATCH_SIZE if batch_size is None else batch_size
        all_sents: list[str] = []
        review_slices: list[tuple[int, int]] = []
        for text in texts:
            sents = split_sentences(text)
            start = len(all_sents)
            all_sents.extend(sents)
            review_slices.append((start, len(all_sents)))

        # Deduplicate unique sentences and reuse in-memory cache when enabled
        unique_sents = list(dict.fromkeys(all_sents))
        if use_cache:
            to_encode = [s for s in unique_sents if s not in _SENTENCE_EMB_CACHE]
        else:
            to_encode = unique_sents

        if to_encode:
            new_embs = _encode_texts_batched(
                model,
                to_encode,
                batch_size=bs,
                char_cap=512,
                progress_label="Detecting themes (sentences)",
                progress_cb=progress_cb,
            )
            if use_cache:
                if len(_SENTENCE_EMB_CACHE) + len(to_encode) > MAX_SENTENCE_CACHE_SIZE:
                    _SENTENCE_EMB_CACHE.clear()
                for s, emb in zip(to_encode, new_embs):
                    _SENTENCE_EMB_CACHE[s] = emb
                sent_emb_lookup = _SENTENCE_EMB_CACHE
            else:
                sent_emb_lookup = dict(zip(to_encode, new_embs))
        else:
            sent_emb_lookup = _SENTENCE_EMB_CACHE
            if progress_cb is not None:
                progress_cb(1.0, f"Detecting themes (sentences) ({len(all_sents):,}/{len(all_sents):,} cached)")

        # Compute similarities once per unique sentence, then aggregate max per review
        unique_embs = np.vstack([sent_emb_lookup[s] for s in unique_sents])
        unique_sims = np.matmul(unique_embs, theme_embs.T)
        sent_to_uid = {s: idx for idx, s in enumerate(unique_sents)}

        sim_matrix = np.zeros((n_reviews, n_themes), dtype=np.float32)
        best_sentences: list[dict[str, str]] = []
        theme_cols = np.arange(n_themes)

        for r_i, (s_start, s_end) in enumerate(review_slices):
            if s_start == s_end:
                best_sentences.append({t: "" for t in THEME_NAMES})
                continue
            r_sents = all_sents[s_start:s_end]
            uids = [sent_to_uid[s] for s in r_sents]
            block = unique_sims[uids]  # (num_sents, n_themes)
            best_rel = np.argmax(block, axis=0)
            sim_matrix[r_i] = block[best_rel, theme_cols]
            best_sentences.append(
                {THEME_NAMES[t_idx]: r_sents[int(best_rel[t_idx])] for t_idx in range(n_themes)}
            )

    assigned: list[list[str]] = []
    for row in sim_matrix:
        matched = [
            THEME_NAMES[i]
            for i in np.argsort(-row)
            if float(row[i]) >= eff_threshold
        ]
        assigned.append(matched)

    return assigned, sim_matrix, best_sentences


def predict_themes(
    texts: list[str],
    threshold: float | None = None,
    method: str = METHOD,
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
        batch_size=batch_size,
        progress_cb=progress_cb,
        use_cache=use_cache,
    )
    return assigned, (sim_matrix if return_scores else None)

"""Step 3: Multi-label theme tagging via dense sentence embeddings (all-MiniLM-L6-v2)."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
from sentence_transformers import SentenceTransformer

from .sentiment import format_eta

THEME_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Upfront documented cosine-similarity threshold (NOT tuned on the 60 hand-labeled reviews).
# Kept constant while refining theme anchor descriptions on unlabeled reviews_sample.csv;
# evaluate.py also reports a sensitivity table across [0.25, 0.30, 0.35, 0.40, 0.45].
THEME_SIMILARITY_THRESHOLD = 0.35

DEFAULT_BATCH_SIZE = 64

# Calibrated theme anchor descriptions (inspected on unlabeled reviews_sample.csv only)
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


def predict_themes(
    texts: list[str],
    threshold: float = THEME_SIMILARITY_THRESHOLD,
    batch_size: int = DEFAULT_BATCH_SIZE,
    progress_cb: Callable[[float, str], None] | None = None,
    return_scores: bool = False,
) -> tuple[list[list[str]], np.ndarray | None]:
    """Embed reviews in batches with length-sorted batching and ETA reporting.

    SentenceTransformer automatically truncates inputs beyond its max_seq_length (256 tokens).
    Returns:
      - assigned_themes: list of theme-name lists per review (multi-label allowed)
      - similarity_matrix: optional (N, 7) numpy array of cosine similarities
    """
    if not texts:
        empty_scores = np.zeros((0, len(THEME_NAMES)), dtype=np.float32) if return_scores else None
        return [], empty_scores

    model, theme_embs = load_theme_model()
    total = len(texts)
    char_cap = 1280
    order = sorted(range(total), key=lambda i: min(len(texts[i]), char_cap))
    work_weights = [float(max(20, min(len(texts[i]), char_cap))) ** 1.15 for i in order]
    total_work = sum(work_weights)
    work_done = 0.0

    sim_matrix = np.zeros((total, len(THEME_NAMES)), dtype=np.float32)
    t_start = time.perf_counter()

    for start in range(0, total, batch_size):
        batch_indices = order[start : start + batch_size]
        batch = [texts[i] for i in batch_indices]
        review_embs = model.encode(
            batch,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        batch_sims = np.matmul(review_embs, theme_embs.T)
        sim_matrix[batch_indices] = batch_sims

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
            progress_cb(
                done / total,
                f"Detecting themes ({done:,}/{total:,} reviews){eta_str}",
            )

    assigned: list[list[str]] = []
    for row in sim_matrix:
        matched = [
            THEME_NAMES[i]
            for i in np.argsort(-row)
            if float(row[i]) >= threshold
        ]
        assigned.append(matched)

    return assigned, (sim_matrix if return_scores else None)

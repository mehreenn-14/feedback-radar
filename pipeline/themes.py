"""Step 3: Multi-label theme tagging via dense sentence embeddings (all-MiniLM-L6-v2)."""

from __future__ import annotations

from typing import Callable

import numpy as np
from sentence_transformers import SentenceTransformer

THEME_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Upfront documented cosine-similarity threshold (NOT tuned on the 60 hand-labeled reviews).
# Chosen from unlabeled topic-coverage sanity on reviews_sample.csv; evaluate.py also reports
# a sensitivity table across [0.25, 0.30, 0.35, 0.40, 0.45].
THEME_SIMILARITY_THRESHOLD = 0.35

DEFAULT_BATCH_SIZE = 64

# Short restaurant-contextualized anchors for each of the 7 themes
THEME_DEFINITIONS: dict[str, str] = {
    "food quality": (
        "The restaurant food quality, taste, flavor, freshness, cooking, portion size, "
        "delicious meal or bland overcooked dishes."
    ),
    "delivery": (
        "Restaurant food delivery, takeout, to-go order, carryout, delivery driver, "
        "packaging, and online ordering."
    ),
    "price": (
        "Restaurant meal prices, food cost, expensive or overpriced menu, cheap affordable "
        "dining, value for money, and the bill."
    ),
    "staff": (
        "Restaurant staff, waiter, waitress, server, bartender, hostess, manager, "
        "friendly attentive customer service or rude employees."
    ),
    "cleanliness": (
        "Restaurant cleanliness, dirty tables, filthy bathrooms, hygiene, sanitary "
        "conditions, bugs, or clean dining area."
    ),
    "order accuracy": (
        "Restaurant order accuracy, wrong food order, missing items, forgot a dish, "
        "incorrect meal, or billing mistake."
    ),
    "wait time": (
        "Restaurant wait time, slow service, waiting for a table, long line, food took "
        "forever, or quick prompt seating."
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
    """Embed reviews in batches and assign all themes with cosine similarity >= threshold.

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
    order = sorted(range(total), key=lambda i: len(texts[i]))
    sim_matrix = np.zeros((total, len(THEME_NAMES)), dtype=np.float32)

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

        if progress_cb is not None:
            done = min(start + batch_size, total)
            progress_cb(done / total, f"Detecting themes ({done:,}/{total:,} reviews)...")
    assigned: list[list[str]] = []
    for row in sim_matrix:
        matched = [
            THEME_NAMES[i]
            for i in np.argsort(-row)
            if float(row[i]) >= threshold
        ]
        assigned.append(matched)

    return assigned, (sim_matrix if return_scores else None)

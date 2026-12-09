"""Step 2: Pretrained CPU sentiment classification (loaded once at startup, batched)."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROBERTA_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
DISTILBERT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
DEFAULT_SENTIMENT_MODEL = ROBERTA_MODEL

# Upfront documented threshold (NOT tuned on the 60 hand-labeled reviews):
# For binary DistilBERT SST-2, predictions with max softmax probability below this
# threshold are mapped to "neutral" to align with the 3-class evaluation schema.
DISTILBERT_NEUTRAL_THRESHOLD = 0.75

MAX_TOKEN_LENGTH = 512
DEFAULT_BATCH_SIZE = 8

# Module-level cache so models are loaded ONCE per process, never per click
_MODEL_CACHE: dict[str, tuple[AutoTokenizer, AutoModelForSequenceClassification]] = {}


def load_sentiment_model(
    model_name: str = DEFAULT_SENTIMENT_MODEL,
) -> tuple[AutoTokenizer, AutoModelForSequenceClassification]:
    """Load tokenizer + classifier onto CPU once and cache in memory."""
    if model_name not in _MODEL_CACHE:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model.to("cpu")
        model.eval()
        _MODEL_CACHE[model_name] = (tokenizer, model)
    return _MODEL_CACHE[model_name]


def _normalize_label(raw_label: str) -> str:
    low = raw_label.strip().lower()
    if "neg" in low or low == "label_0":
        return "negative"
    if "neu" in low or low == "label_1":
        return "neutral"
    if "pos" in low or low == "label_2":
        return "positive"
    return low


def predict_sentiment(
    texts: list[str],
    model_name: str = DEFAULT_SENTIMENT_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    neutral_threshold: float = DISTILBERT_NEUTRAL_THRESHOLD,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, list]:
    """Run batched CPU sentiment prediction with explicit truncation to 512 tokens.

    Returns dict with keys:
      - sentiment: list[str] in {"negative", "neutral", "positive"}
      - confidence: list[float] (probability of chosen class, or max prob)
      - neg_score: list[float] (probability of negative class, used for ranking quotes)
      - pos_score: list[float] (probability of positive class)
    """
    if not texts:
        return {"sentiment": [], "confidence": [], "neg_score": [], "pos_score": []}

    tokenizer, model = load_sentiment_model(model_name)
    id2label = model.config.id2label
    num_labels = len(id2label)
    is_binary = num_labels == 2

    # Clamp max_length cleanly (RoBERTa tokenizer.model_max_length can be huge int)
    model_max_pos = getattr(model.config, "max_position_embeddings", MAX_TOKEN_LENGTH)
    # RoBERTa reserves 2 positions for padding offset, so 514 -> 512 usable tokens
    effective_max_len = min(MAX_TOKEN_LENGTH, model_max_pos - 2 if model_max_pos == 514 else model_max_pos)

    # Identify label indices cleanly
    norm_labels = {int(idx): _normalize_label(lbl) for idx, lbl in id2label.items()}
    neg_idx = next((i for i, l in norm_labels.items() if l == "negative"), 0)
    pos_idx = next((i for i, l in norm_labels.items() if l == "positive"), num_labels - 1)

    total = len(texts)
    # Sort indices by character length so batches avoid wasting CPU compute on
    # padding short reviews to match a single long review in the same batch.
    # Original order is restored after inference (mathematically identical outputs).
    order = sorted(range(total), key=lambda i: len(texts[i]))

    sentiments: list[str] = [""] * total
    confidences: list[float] = [0.0] * total
    neg_scores: list[float] = [0.0] * total
    pos_scores: list[float] = [0.0] * total

    for start in range(0, total, batch_size):
        batch_indices = order[start : start + batch_size]
        batch = [texts[i] for i in batch_indices]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=effective_max_len,
            return_tensors="pt",
        )
        with torch.inference_mode():
            logits = model(**encoded).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        for orig_idx, row_probs in zip(batch_indices, probs):
            max_idx = int(np.argmax(row_probs))
            max_prob = float(row_probs[max_idx])
            neg_p = float(row_probs[neg_idx])
            pos_p = float(row_probs[pos_idx])

            if is_binary:
                if max_prob < neutral_threshold:
                    label = "neutral"
                    conf = 1.0 - max_prob
                else:
                    label = norm_labels[max_idx]
                    conf = max_prob
            else:
                label = norm_labels[max_idx]
                conf = max_prob

            sentiments[orig_idx] = label
            confidences[orig_idx] = round(conf, 4)
            neg_scores[orig_idx] = round(neg_p, 4)
            pos_scores[orig_idx] = round(pos_p, 4)

        if progress_cb is not None:
            done = min(start + batch_size, total)
            progress_cb(done / total, f"Analyzing sentiment ({done:,}/{total:,} reviews)...")

    return {
        "sentiment": sentiments,
        "confidence": confidences,
        "neg_score": neg_scores,
        "pos_score": pos_scores,
    }

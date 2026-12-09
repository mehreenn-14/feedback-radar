"""Step 2: Pretrained CPU sentiment classification (loaded once at startup, batched)."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import load_shared_config

_CFG = load_shared_config()

ROBERTA_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
DISTILBERT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
DEFAULT_SENTIMENT_MODEL = str(_CFG["models"]["sentiment_python"])

# Upfront documented threshold loaded from space/themes.json (NOT tuned on evaluation labels):
# For binary DistilBERT SST-2, predictions with max softmax probability below this
# threshold are mapped to "neutral" to align with the 3-class evaluation schema.
DISTILBERT_NEUTRAL_THRESHOLD = float(_CFG["thresholds"]["distilbert_neutral_threshold"])

# Truncate long reviews to 256 tokens using head+tail (127 start + 127 end + 2 special
# tokens) so both the opening context and closing verdict are preserved on CPU.
MAX_TOKEN_LENGTH = int(_CFG["limits"]["max_token_length"])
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


def format_eta(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    if secs < 60:
        return f"~{secs}s left"
    mins, rem = divmod(secs, 60)
    return f"~{mins}m {rem:02d}s left"


def encode_head_tail_batch(
    tokenizer: AutoTokenizer,
    batch: list[str],
    max_length: int,
    head_tail: bool = True,
) -> dict[str, torch.Tensor]:
    """Tokenize a batch with either head+tail truncation (start + end) or head-only truncation."""
    if not head_tail:
        return tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

    bos_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    eos_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    prefix = [bos_id] if bos_id is not None else []
    suffix = [eos_id] if eos_id is not None else []
    content_limit = max(2, max_length - len(prefix) - len(suffix))
    head_len = content_limit // 2
    tail_len = content_limit - head_len

    # Tokenize without truncation or special tokens, then splice start + end if long
    raw_ids = tokenizer(
        batch,
        add_special_tokens=False,
        truncation=False,
        padding=False,
        verbose=False,
    )["input_ids"]

    sequences: list[list[int]] = []
    for ids in raw_ids:
        if len(ids) > content_limit:
            ids = ids[:head_len] + ids[-tail_len:]
        sequences.append(prefix + ids + suffix)

    max_seq = max(len(s) for s in sequences)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    input_ids = torch.full((len(sequences), max_seq), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(sequences), max_seq), dtype=torch.long)
    for row_idx, seq in enumerate(sequences):
        seq_len = len(seq)
        input_ids[row_idx, :seq_len] = torch.tensor(seq, dtype=torch.long)
        attention_mask[row_idx, :seq_len] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def predict_sentiment(
    texts: list[str],
    model_name: str = DEFAULT_SENTIMENT_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    neutral_threshold: float = DISTILBERT_NEUTRAL_THRESHOLD,
    max_length: int = MAX_TOKEN_LENGTH,
    head_tail: bool = True,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, list]:
    """Run batched CPU sentiment prediction with length-sorted batching and ETA reporting.

    By default, truncates long reviews to `MAX_TOKEN_LENGTH = 256` tokens using head+tail
    truncation (keeping both the start and the end of long reviews).
    """
    if not texts:
        return {"sentiment": [], "confidence": [], "neg_score": [], "pos_score": []}

    tokenizer, model = load_sentiment_model(model_name)
    id2label = model.config.id2label
    num_labels = len(id2label)
    is_binary = num_labels == 2

    # Respect model's architectural maximum (RoBERTa max_position_embeddings=514 -> 512 tokens)
    model_max_pos = getattr(model.config, "max_position_embeddings", 512)
    arch_limit = model_max_pos - 2 if model_max_pos == 514 else model_max_pos
    effective_max_len = min(max_length, arch_limit)

    norm_labels = {int(idx): _normalize_label(lbl) for idx, lbl in id2label.items()}
    neg_idx = next((i for i, l in norm_labels.items() if l == "negative"), 0)
    pos_idx = next((i for i, l in norm_labels.items() if l == "positive"), num_labels - 1)

    total = len(texts)
    # Sort by capped character length so batches minimize padding waste; restore order afterward.
    char_cap = effective_max_len * 5
    order = sorted(range(total), key=lambda i: min(len(texts[i]), char_cap))
    # Work weights approximate compute per review so ETA stays accurate across length-sorted batches
    work_weights = [float(max(20, min(len(texts[i]), char_cap))) ** 1.25 for i in order]
    total_work = sum(work_weights)
    work_done = 0.0

    sentiments: list[str] = [""] * total
    confidences: list[float] = [0.0] * total
    neg_scores: list[float] = [0.0] * total
    pos_scores: list[float] = [0.0] * total

    t_start = time.perf_counter()

    for start in range(0, total, batch_size):
        batch_indices = order[start : start + batch_size]
        batch = [texts[i] for i in batch_indices]
        encoded = encode_head_tail_batch(
            tokenizer,
            batch,
            max_length=effective_max_len,
            head_tail=head_tail,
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

        work_done += sum(work_weights[start : start + batch_size])
        if progress_cb is not None:
            done = min(start + batch_size, total)
            elapsed = time.perf_counter() - t_start
            # Skip first 2 batches for ETA so one-time CPU kernel warmup doesn't spike the estimate
            if done >= total:
                eta_str = ""
            elif start < 2 * batch_size or work_done <= 0:
                eta_str = " — estimating time left..."
            else:
                eta = elapsed * max(0.0, total_work - work_done) / work_done
                eta_str = f" — {format_eta(eta)}"
            progress_cb(
                done / total,
                f"Analyzing sentiment ({done:,}/{total:,} reviews){eta_str}",
            )

    return {
        "sentiment": sentiments,
        "confidence": confidences,
        "neg_score": neg_scores,
        "pos_score": pos_scores,
    }

---
title: Feedback Radar
emoji: 🍽️
colorFrom: red
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
---

# Feedback Radar

**Feedback Radar** turns a CSV of restaurant customer reviews into sentiment labels, recurring operational themes, interactive charts, and a plain-English **"What to Fix First"** action plan — built for a non-technical restaurant owner.

> **Privacy first — 100% in your browser:** All CSV parsing and AI inference run locally inside your browser using [Transformers.js](https://huggingface.co/docs/transformers.js) in a Web Worker. **No customer reviews are ever uploaded to a server**, and no API keys or logins are required.
>
> **Why a Static Space?** Hugging Face restricts Gradio Spaces for new free accounts (see [Hugging Face Spaces Overview](https://huggingface.co/docs/hub/en/spaces-overview)), so this app is deployed as a self-contained Static Space (`sdk: static`) with zero backend compute.

---

## How It Works

1. **Validate CSV (`app.js`, `papaparse@5.7.1`)** — Accepts any CSV with a review text column (`review`, `text`, `comment`, `reviews`, `feedback`, etc.) plus optional `date`, `rating`, and `branch` columns. Handles empty files, missing columns, blank rows, UTF-8 / CP1252 encodings, non-English warnings, and caps runs at `500` rows (reproducible random sample) for smooth browser turnaround.
2. **Sentiment (`worker.js`)** — Classifies each review with quantized ONNX DistilBERT SST-2 (`max_prob < 0.75 -> neutral`, 256-token head+tail truncation so opening context and closing verdicts are kept).
3. **Theme Tagging (`worker.js`)** — Uses a **different technique** from sentiment: sentence-level semantic embeddings (`all-MiniLM-L6-v2` ONNX) matched against 7 restaurant operational themes (`food quality`, `delivery`, `price`, `staff`, `cleanliness`, `order accuracy`, `wait time`) at cosine similarity `>= 0.45`, with a hybrid contextual keyword + `>= 0.15` rule for `delivery` and wait-staff masking for `wait time`. All rules live in `themes.json`.
4. **Non-Generative Summary & Charts (`app.js`, `chart.js@4.6.3`)** — No generative LLM. Ranks themes by negative mention count (**Fix First**), flags severity (`Serious`, `Serious (low volume)`, or `Too few to judge` under 5 mentions), displays the triggering sentence from the most negative reviews, plots sentiment by theme (plus monthly trend when a `date` column exists), and lets you download `feedback_radar_results.csv`.

---

## Models, Weights & Licenses (Model Card)

All model licenses and quantized ONNX file sizes were verified directly from the Hugging Face Hub:

| Component | Model / Dataset | Quantized Size (`q8`) | License | Role |
| :--- | :--- | ---: | :--- | :--- |
| Sentiment | [`Xenova/distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/Xenova/distilbert-base-uncased-finetuned-sst-2-english) | ~65.1 MB | **Apache 2.0** (inherited from [`distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert-base-uncased-finetuned-sst-2-english)) | Binary SST-2 classifier (`max_prob < 0.75 -> neutral`) |
| Theme Embeddings | [`Xenova/all-MiniLM-L6-v2`](https://huggingface.co/Xenova/all-MiniLM-L6-v2) | ~22.6 MB | **Apache 2.0** (`apache-2.0`) | Sentence-level multi-label theme matching |
| Demo Review Texts | [`Yelp/yelp_review_full`](https://huggingface.co/datasets/Yelp/yelp_review_full) | — | **Yelp Dataset License** ([Yelp Dataset Agreement](https://s3-media3.fl.yelpcdn.com/assets/srv0/engineering_pages/bea5c1e92bf3/assets/vendor/yelp-dataset-agreement.pdf)) | Review text in `demo_150.csv` (**non-commercial, educational use only**; `date` & `branch` columns are **SIMULATED**) |

**Pinned browser libraries (no build step):** `@huggingface/transformers@4.3.2`, `papaparse@5.7.1`, `chart.js@4.6.3`.

---

## Supported Languages

- **English only.** Both models are trained for English text. Accuracy on Urdu, Roman Urdu, and mixed-language reviews is lower. The app shows a permanent language notice and displays an automatic warning when an uploaded CSV appears mostly non-English.

---

## Evaluation Summary (Deployed Browser Pipeline)

Evaluated in headless Chrome directly on this Static Space against 60 English restaurant reviews (labels were **first drafted by an AI assistant, then reviewed and corrected by the author** — `60 / 60` reviewed, `3` changed; no threshold was tuned on these labels) plus 25 human-authored Roman Urdu reviews:

- **English Sentiment (`N = 60`):** Accuracy **0.800** (48/60), Macro-F1 **0.573** (`negative` F1 `0.870`, `positive` F1 `0.848`, `neutral` F1 `0.000` on 8 neutral reviews).
- **Roman Urdu / Mixed Sentiment (`N = 25`):** Accuracy **0.520** (13/25, **-0.280** vs. English), Macro-F1 **0.284** — `8 / 9` positive Roman Urdu reviews are misclassified as negative, and the automatic non-English warning triggers cleanly (`88%` flagged).
- **Themes (`N = 60`, multi-label):** Micro P / R / F1 = `0.804 / 0.297 / 0.434`; Macro-F1 across themes with `>= 5` examples (6/7 themes) = **0.400** (`delivery` has 3 examples and is *not reliably measured*).
- **Python FP32 vs. Browser ONNX `q8` parity:** **96.19%** sentiment agreement (`202 / 210` across English `to_label.csv` + `demo_150.csv`), **100.0%** (`25 / 25`) on Roman Urdu, and **91.9%–100.0%** per-theme agreement.
- **Local Chrome timings:** one-time download **~87.7 MB** (cached by the browser after first visit); `demo_150.csv` (150 reviews) completes in ~1.7–1.9 minutes (~66–75s per 100 reviews on a 2-core laptop CPU).

---

## Known Limitations & Responsible Use

- **Small evaluation set & rare themes:** 60 evaluation reviews (100% author-reviewed) and rare themes (`delivery` support 3, `order accuracy` 5, `cleanliness` 6) mean precision/recall estimates have wide uncertainty.
- **Simulated demo metadata & dine-in skew:** `date` and `branch` in `demo_150.csv` are **SIMULATED**. Underlying Yelp reviews predominantly reflect dine-in visits rather than modern delivery apps.
- **One-time download & row cap:** The first visit downloads ~87.7 MB of ONNX weights (cached locally thereafter). Files over `500` rows analyse a reproducible 500-row sample. Long reviews are truncated to 256 tokens (head+tail).
- **Bias & misuse risks:** Pretrained English models can reflect dialect or cultural biases. **Never use automated review scores alone to penalize or discipline individual staff members** — always read the full customer reviews and verify context directly.

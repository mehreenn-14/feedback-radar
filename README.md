---
title: Feedback Radar
emoji: 🍽️
colorFrom: red
colorTo: yellow
sdk: gradio
app_file: app.py
pinned: false
---

# Feedback Radar

**Feedback Radar** turns a CSV file of restaurant customer reviews into sentiment labels, recurring operational themes, interactive charts, and a plain-English **"What to Fix First"** priority list — running entirely on **free CPU hardware** with no paid APIs or secrets.

Designed for a non-technical restaurant owner who wants fast, clear answers to three questions:
1. What do customers love?
2. What are customers angry about?
3. What should I fix first?

---

## How the Pipeline Works

1. **Input & Validation (`pipeline/validate.py`)** — Accepts a CSV with a review column (`review`, `text`, `comment`, etc.) and optional `date`, `rating`, and `branch` columns. Gracefully handles empty files, missing columns, blank rows, non-UTF-8 encodings, very long reviews (truncated to the model's 512-token limit), and warns when a file looks mostly non-English.
2. **Sentiment Classification (`pipeline/sentiment.py`)** — Pretrained transformer loaded **once at startup** (never per click), running batched length-sorted CPU inference with progress updates.
   - Primary 3-class model: `cardiffnlp/twitter-roberta-base-sentiment-latest` (`negative`, `neutral`, `positive`).
   - Comparison binary model (evaluated in `compare.py`): `distilbert-base-uncased-finetuned-sst-2-english`, with low-confidence predictions (`max_prob < 0.75`) mapped to `"neutral"` to handle the binary-to-3-class label mismatch explicitly.
3. **Theme Tagging (`pipeline/themes.py`)** — Uses a **different technique** from sentiment: dense sentence embeddings (`sentence-transformers/all-MiniLM-L6-v2`) with multi-label cosine similarity against 7 short restaurant theme descriptions: `food quality`, `delivery`, `price`, `staff`, `cleanliness`, `order accuracy`, and `wait time`.
4. **Non-Generative Summary (`pipeline/summary.py`)** — No generative LLM. Ranks themes by `negative share × volume` ("Fix first"), extracts the 2–3 most negative customer quotes per theme, generates a plain-English summary from deterministic templates, and renders interactive Plotly charts.

### Upfront Threshold Methodology (No Test-Set Leakage)
- `DISTILBERT_NEUTRAL_THRESHOLD = 0.75` and `THEME_SIMILARITY_THRESHOLD = 0.35` were chosen **up front** from sensible defaults and unlabeled coverage sanity checks on `data/reviews_sample.csv`.
- **The 60 hand-labeled reviews in `data/to_label.csv` were NOT used to tune either threshold.**
- Once hand-labeling is complete, `evaluate.py` reports a sensitivity table across 5 threshold values so the precision/recall trade-off is transparent.

---

## Models & Dataset Credits (Model Card)

All licenses below were verified directly from their Hugging Face model/dataset cards:

| Component | Artifact | License | Role |
| :--- | :--- | :--- | :--- |
| Sentiment (3-class) | [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) | **CC BY 4.0** (`cc-by-4.0`) | Default 3-class sentiment classifier |
| Sentiment (binary comparison) | [`distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert-base-uncased-finetuned-sst-2-english) | **Apache 2.0** (`apache-2.0`) | Comparison baseline in `compare.py` |
| Theme embeddings | [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | **Apache 2.0** (`apache-2.0`) | Multi-label semantic theme matching |
| Review dataset | [`Yelp/yelp_review_full`](https://huggingface.co/datasets/Yelp/yelp_review_full) | **Yelp Dataset License** ([Yelp Dataset Agreement](https://s3-media3.fl.yelpcdn.com/assets/srv0/engineering_pages/bea5c1e92bf3/assets/vendor/yelp-dataset-agreement.pdf)) | Source text for demo & evaluation samples (**non-commercial, educational use only**) |

---

## Data Preparation (`build_data.py`)

- **Streaming slice only:** Streamed the first **20,000 rows** of `Yelp/yelp_review_full` (`train`, `streaming=True`) rather than downloading all 650,000 rows (`text -> review`, `label + 1 -> rating` on a 1–5 scale).
- **Tightened restaurant filter:** Because Yelp covers all business types (barbers, airports, hardware stores, clinics, etc.), `build_data.py` defines named constants `RESTAURANT_KEYWORDS` and `NON_RESTAURANT_KEYWORDS`:
  - Drops reviews `<5` words (`20,000 -> 19,880`, removed `120`).
  - Requires **at least 2 distinct restaurant keyword groups** AND excludes obvious non-restaurant terms (`barber`, `salon`, `haircut`, `dentist`, `doctor`, `airport`, `gym`, `mechanic`, `car wash`, `hotel room`, `apartment`, etc.): `19,880 -> 10,918` (removed `8,962`: `2,519` non-restaurant hits + `6,443` with `<2` restaurant keywords).
- **PII scan:** Dropped **67** reviews matching email (`0`), phone number (`3`), or URL (`65`) regex patterns (`10,918 -> 10,851` clean restaurant reviews).
- **Delivery / takeout coverage:** Defined a named `DELIVERY_KEYWORDS` constant (`deliver`, `delivery`, `takeout`, `take-out`, `take out`, `to go`, `driver`, `courier`, `doordash`, `grubhub`, `uber eats`, `order online`, `app`) with contextual matching to avoid false positives like `"want to go back"`.
  - `data/reviews_sample.csv` (`2,000` reviews, balanced `400` per star `1–5`, plus `20` long reviews `>=500` words for truncation testing) contains **233 delivery/takeout reviews** (`225` strong non-`"app"` matches, exceeding the `>=150` target).
  - `data/to_label.csv` (`60` reviews, star ratings hidden, empty `true_sentiment` and `true_themes`) includes **9 delivery/takeout reviews**, **16 three-star reviews** alongside mixed/sarcastic cases, and **0 non-restaurant reviews**.
- **Simulated demo columns:** For `data/reviews_sample.csv` **ONLY**, `date` (`2025-01-01` to `2025-12-31`) and `branch` (`Downtown`, `Midtown`, `Westside`) are **SIMULATED** for UI demonstration. Both this README and the app label them clearly as simulated.
- **Scale & stretch-goal files:**
  - `data/stress_5000.csv`: `5,000` rows sampled/duplicated from `reviews_sample.csv` for scale testing.
  - `data/roman_urdu_placeholder.csv`: header-only (`review,true_sentiment`) for human-authored Roman Urdu / mixed-language evaluation.

---

## Supported Languages, Limitations, Bias & Misuse Risks

- **Supported languages:** **English only.** Both `twitter-roberta-base-sentiment-latest` and `all-MiniLM-L6-v2` are English models. Accuracy on Urdu, Roman Urdu, and code-switched reviews is noticeably lower; the app displays a permanent language notice and triggers an automatic warning when an uploaded CSV appears mostly non-English.
- **Dataset coverage limitation (dine-in skew):** Yelp's public review corpus predominantly reflects **dine-in** restaurant visits (and largely predates modern third-party delivery apps such as DoorDash and Uber Eats). Delivery and takeout reviews had to be explicitly oversampled to guarantee evaluation coverage (`233` of `2,000` sample reviews), and modern app/courier complaints remain underrepresented compared with dine-in reviews.
- **Sarcasm, mixed reviews & truncation:** Sarcastic praise (*"great job making us wait an hour"*) and mixed reviews (*"amazing pasta, rude server"*) remain challenging for single-label sentiment classifiers. Reviews exceeding `512` tokens (sentiment) or `256` tokens (MiniLM embeddings) are truncated, which can miss complaints written only at the end of very long reviews.
- **Bias & misuse risks:** Pretrained social-media and web corpora can encode demographic, regional, or dialect biases (for example, scoring informal or non-standard English differently). **Do not use automated review scores as the sole basis for firing, penalizing, or disciplining individual staff members** — always inspect the underlying customer quotes and verify context directly.

---

## Measured Timings (Local CPU)

> **Important:** All timings below were measured **locally** on a 2-physical-core / 4-thread laptop CPU (PyTorch default `2` threads, FP32, batch size `8` for sentiment, `64` for theme embeddings, length-sorted batching). After deploying to a Hugging Face Space, check the live **"Runtime on this CPU"** line displayed directly in the app to re-measure on the Space's free CPU.

| Workload | Rows | Total Time (Local CPU) | Sec / 100 Reviews | Breakdown |
| :--- | ---: | ---: | ---: | :--- |
| Startup model load (once) | — | 4.31s | — | Sentiment + MiniLM loaded once & cached |
| `data/reviews_sample.csv` | 2,000 | 828.67s | 41.43s | validate 0.25s · sentiment 726.29s · themes 101.50s · summary 0.62s |
| `data/stress_5000.csv` | 5,000 | 2,197.71s | 43.95s | validate 0.71s · sentiment 1,866.84s · themes 329.20s · summary 0.97s |

---

## Model Comparison & Evaluation Results

*Pending human hand-labeling of `data/to_label.csv` (60 reviews, star ratings hidden) and optional Roman Urdu reviews in `data/roman_urdu_placeholder.csv`.*

- **Sentiment model comparison (`compare.py`):** Will compare `distilbert-base-uncased-finetuned-sst-2-english` (neutral threshold `0.75`) vs. `cardiffnlp/twitter-roberta-base-sentiment-latest` on the 60 hand-labeled reviews (accuracy, macro-F1, sec/100 reviews).
- **Pipeline evaluation (`evaluate.py`):** Will report sentiment accuracy, per-class precision/recall/F1, confusion matrix, multi-label theme precision/recall, threshold sensitivity tables, and Roman Urdu accuracy delta.
- **Secondary sanity check (star ratings):** Will report agreement between pipeline sentiment and Yelp star ratings across the full 2,000-row sample. **Star ratings are NOT ground truth** (e.g., 3-star reviews are often mixed or mildly negative, and some 4-star reviews complain about wait time or price).
- **Failure analysis (`failure_analysis.py`):** Will export misclassified reviews for human inspection and 5+ written failure-case explanations.

---

## Running Locally

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python build_data.py
python app.py
```

No API keys, tokens, or custom wheel index URLs are required. `requirements.txt` installs directly from standard PyPI for both local development and Hugging Face Spaces deployment.

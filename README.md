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

1. **Input & Validation (`pipeline/validate.py`)** — Accepts a CSV with a review column (`review`, `text`, `comment`, etc.) and optional `date`, `rating`, and `branch` columns. Gracefully handles empty files, missing columns, blank rows, non-UTF-8 encodings, and warns when a file looks mostly non-English. Applies a default per-run row cap (`DEFAULT_MAX_ROWS = 500`, sampling deterministically and displaying *"Analysed a random sample of 500 of N reviews"*) for fast free-CPU turnaround, while keeping full-file processing available via `max_rows=None` for `compare.py` and `evaluate.py`.
2. **Sentiment Classification (`pipeline/sentiment.py`)** — Pretrained transformer loaded **once at startup** (never per click), running batched length-sorted CPU inference with live progress and estimated time remaining (ETA). Long reviews are truncated to **256 tokens using head+tail truncation** (keeping the first 127 and last 127 content tokens + 2 special tokens) so both opening context and closing verdicts are preserved.
   - Primary 3-class model: `cardiffnlp/twitter-roberta-base-sentiment-latest` (`negative`, `neutral`, `positive`).
   - Comparison binary model (evaluated in `compare.py`): `distilbert-base-uncased-finetuned-sst-2-english`, with low-confidence predictions (`max_prob < 0.75`) mapped to `"neutral"` to handle the binary-to-3-class label mismatch explicitly.
3. **Theme Tagging (`pipeline/themes.py`)** — Uses a **different technique** from sentiment: dense sentence embeddings (`sentence-transformers/all-MiniLM-L6-v2`) with multi-label cosine similarity against 7 short restaurant theme descriptions (`food quality`, `delivery`, `price`, `staff`, `cleanliness`, `order accuracy`, `wait time`). Two methods are implemented and controlled by the `METHOD` constant (default: `"sentence_level"`, with both kept available for `compare.py` so the final choice is based on the 60-review evaluation set):
   - **`whole_review`** (threshold `0.35`): embeds each full review into one vector and compares it to each theme description.
   - **`sentence_level`** (default): splits each review into sentences with a lightweight rule-based regex splitter (no heavy model), embeds unique sentences in batches (with an in-memory cache), and assigns a theme if **any** sentence matches:
     - **Standard themes (`food quality`, `price`, `staff`, `cleanliness`, `order accuracy`, `wait time`):** cosine similarity `>= 0.45` (`SENTENCE_SIMILARITY_THRESHOLD`).
     - **Delivery & Takeout (hybrid rule):** sentence must match `DELIVERY_KEYWORDS` via the contextual delivery/takeout matcher (shared with `build_data.py`) **and** have cosine similarity `>= 0.15` (`DELIVERY_HYBRID_THRESHOLD`).
     - **Wait Time masking:** before scoring against the `wait time` theme embedding, the terms `"wait staff"`, `"waiter"`, `"waitress"`, `"waiters"`, and `"waitresses"` are masked to `"staff"` so staff titles containing `"wait"` do not trigger `wait time` (all other 6 themes still score the unmasked sentence).
4. **Non-Generative Summary (`pipeline/summary.py`)** — No generative LLM. Ranks themes by the **number of negative mentions** (equivalent to `negative share × volume`, ties broken by `% negative`), shows `% Negative` directly beside `Mentions`, flags themes with **at least 5 mentions and over 50% negative** as **`Serious`** (or **`Serious (low volume)`** when mentions fall below `max(10, 3% of reviews)`), marks themes with **fewer than 5 mentions** as **`Too few to judge`**, extracts the 2–3 most negative customer quotes per theme, generates a plain-English summary from deterministic templates, and renders interactive Plotly charts.

### Threshold, Hybrid Rule & Theme Description Methodology (No Test-Set Leakage)
- All thresholds, the hybrid delivery rule, and the wait-time masking were chosen strictly from **unlabeled data** (`data/reviews_sample.csv`) — **none of the 60 evaluation reviews in `data/to_label.csv` were inspected or used**:
  - `THEME_SIMILARITY_THRESHOLD = 0.35` (`whole_review`) and `DISTILBERT_NEUTRAL_THRESHOLD = 0.75` (binary DistilBERT neutral mapping) were fixed up front.
  - `SENTENCE_SIMILARITY_THRESHOLD = 0.45` (`sentence_level`) was chosen up front from unlabeled `reviews_sample.csv` because taking the max over ~9.5 sentences per review raises baseline similarity relative to a single whole-review vector (`0.40` over-triggered broad themes; `0.50` reduced rare themes too sharply).
  - **Hybrid delivery rule (`DELIVERY_HYBRID_THRESHOLD = 0.15`):** chosen from unlabeled `reviews_sample.csv`, where pure sentence similarity at `0.45` missed most delivery/takeout reviews (`54` vs. `233` keyword-matched reviews) while letting in non-delivery sentences. Combining the contextual `DELIVERY_KEYWORDS` matcher with `>= 0.15` retains `217` of `233` keyword-matched reviews while filtering out the `16` lowest-similarity incidental mentions (such as `"to-go cup"` or `"to-go box"`).
  - **Wait-time masking:** chosen after observing unlabeled `"wait staff"` / `"waitress"` sentences triggering `wait time`; replacing those 5 terms with `"staff"` before wait-time scoring reduced unlabeled wait-time matches from `274 -> 243` while preserving genuine wait complaints.
- The **theme descriptions were NOT fixed up front**: they were refined after inspecting **30 unlabeled reviews** from `data/reviews_sample.csv` (15 random `order accuracy` matches and 15 random `staff` matches) while keeping the `0.35` threshold constant.
- The **final choice between `whole_review` and `sentence_level`** (and between the two sentiment models) will be made on the 60-review evaluation set via `compare.py`, and `evaluate.py` will also report a sensitivity table across 5 threshold values.

| Theme | Anchor Description (`pipeline/themes.py`) | `whole_review` (`>=0.35`) on `reviews_sample.csv` | `sentence_level` (`>=0.45`, deliv hybrid `>=0.15`, wait masked) |
| :--- | :--- | ---: | ---: |
| `food quality` | *"The restaurant food quality, taste, flavor, freshness, portion size, delicious or bland and overcooked dishes."* | 1,417 (70.9%) | 530 (26.5%) |
| `price` | *"Restaurant prices, cost, bill, expensive or overpriced menu, cheap affordable food, and value for money."* | 633 (31.6%) | 219 (10.9%) |
| `staff` | *"Waiter, waitress, server, and restaurant service quality: friendly, polite, attentive, or rude and unhelpful staff."* | 417 (20.8%) | 366 (18.3%) |
| `wait time` | *"Restaurant wait time, slow service, waiting forever for a table or food, long line, or quick prompt seating."* | 374 (18.7%) | 243 (12.2%) |
| `delivery` | *"Restaurant food delivery, takeout, to-go order, carryout, delivery driver, packaging, and online ordering."* | 187 (9.3%) | 217 (10.8%) |
| `cleanliness` | *"Restaurant cleanliness, dirty tables, filthy bathrooms, hygiene, sanitary conditions, bugs, or clean dining room."* | 65 (3.2%) | 59 (2.9%) |
| `order accuracy` | *"Wrong item brought out, missing items, forgot part of the order, mixed up orders, incorrect substitution, or order mistake."* | 24 (1.2%) | 28 (1.4%) |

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
- **Simulated demo columns & quick demo file:** For `data/reviews_sample.csv` and `data/demo_150.csv` **ONLY**, `date` (`2025-01-01` to `2025-12-31`) and `branch` (`Downtown`, `Midtown`, `Westside`) are **SIMULATED** for UI demonstration. `data/demo_150.csv` is a balanced 150-review subset (`30` per star, including `20` delivery/takeout reviews) used by the app's **"Try the sample file"** button so the live demo finishes in about a minute on free CPU. Both this README and the app label them clearly as simulated.
- **Scale & stretch-goal files:**
  - `data/stress_5000.csv`: `5,000` rows sampled/duplicated from `reviews_sample.csv` for scale testing.
  - `data/roman_urdu_placeholder.csv`: header-only (`review,true_sentiment`) for human-authored Roman Urdu / mixed-language evaluation.

---

## Supported Languages, Limitations, Bias & Misuse Risks

- **Supported languages:** **English only.** Both `twitter-roberta-base-sentiment-latest` and `all-MiniLM-L6-v2` are English models. Accuracy on Urdu, Roman Urdu, and code-switched reviews is noticeably lower; the app displays a permanent language notice and triggers an automatic warning when an uploaded CSV appears mostly non-English.
- **Dataset coverage limitation (dine-in skew):** Yelp's public review corpus predominantly reflects **dine-in** restaurant visits (and largely predates modern third-party delivery apps such as DoorDash and Uber Eats). Delivery and takeout reviews had to be explicitly oversampled to guarantee evaluation coverage (`233` of `2,000` sample reviews), and modern app/courier complaints remain underrepresented compared with dine-in reviews.
- **Sarcasm, mixed reviews & truncation:** Sarcastic praise (*"great job making us wait an hour"*) and mixed reviews (*"amazing pasta, rude server"*) remain challenging for single-label sentiment classifiers. Reviews exceeding `256` tokens are truncated with head+tail truncation (keeping opening + closing 127 content tokens for sentiment; head `256` tokens for MiniLM embeddings), which can omit complaints mentioned only in the middle of very long reviews.
- **Bias & misuse risks:** Pretrained social-media and web corpora can encode demographic, regional, or dialect biases (for example, scoring informal or non-standard English differently). **Do not use automated review scores as the sole basis for firing, penalizing, or disciplining individual staff members** — always inspect the underlying customer quotes and verify context directly.

---

## Measured Timings (Local CPU)

> **Important:** All timings below were measured **locally** on a 2-physical-core / 4-thread laptop CPU (PyTorch default `2` threads, FP32, batch size `8` for sentiment, `64` for theme embeddings, length-sorted batching). After deploying to a Hugging Face Space, check the live **"Runtime on this CPU"** line displayed directly in the app to re-measure on the Space's free CPU.

| Workload | Rows | Truncation | Total Time (Local CPU) | Sec / 100 Reviews | Breakdown |
| :--- | ---: | :--- | ---: | ---: | :--- |
| Startup model load (once) | — | — | 4.31s | — | Sentiment + MiniLM loaded once & cached |
| `data/demo_150.csv` ("Try the sample file", `sentence_level`) | 150 | **256 head+tail** | **63.57s** (~1.1 min) | 42.38s | validate 0.03s · sentiment 50.47s · themes 12.80s · summary 0.28s |
| Default UI cap (`DEFAULT_MAX_ROWS = 500`) | 500 | **256 head+tail** | ~187s (~3.1 min) | 37.44s | Sampled automatically from larger files; full-file mode via `max_rows=None` |
| `data/reviews_sample.csv` (earlier baseline) | 2,000 | 512 head | 828.67s | 41.43s | validate 0.25s · sentiment 726.29s · themes 101.50s · summary 0.62s |
| `data/reviews_sample.csv` (current) | 2,000 | **256 head+tail** | **748.73s** | **37.44s** | validate 0.24s · sentiment 639.47s · themes 108.97s · summary 0.05s |
| `data/stress_5000.csv` (full-file stress test) | 5,000 | 512 head | 2,197.71s | 43.95s | validate 0.71s · sentiment 1,866.84s · themes 329.20s · summary 0.97s |

**Theme-stage comparison on rebuilt `data/demo_150.csv` (`150` reviews, `1,382` sentences, `20` delivery/takeout reviews, local CPU):**
- `whole_review` (`>= 0.35`): **9.28s** (`6.19s / 100 reviews`)
- `sentence_level` (`>= 0.45` std, hybrid delivery `>= 0.15`, wait-time masked, cold uncached): **11.73s** (`7.82s / 100 reviews`, **1.26×** `whole_review`)

**256-token head+tail vs. 512-token agreement on `data/reviews_sample.csv` (`N=2,000`):**
- `369 / 2,000` reviews (`18.4%`) exceeded 254 content tokens and were truncated.
- Agreement on the 369 truncated reviews: **351 / 369 (95.12%)**.
- Overall agreement across all 2,000 reviews: **1,982 / 2,000 (99.10%)**.

---

## How the evaluation labels were made

The evaluation labels for the 60 reviews in `data/to_label.csv` (tracked in `data/labels_review.csv` and `data/labeling_sheet.xlsx`, with Yelp star ratings hidden) were **first drafted by an AI assistant, then reviewed and corrected by me**.

<!-- Update the counts below as more rows are marked reviewed = yes in data/labels_review.csv -->
| Review Status (`data/labels_review.csv`) | Count |
| :--- | ---: |
| Total evaluation reviews | 60 |
| Rows reviewed by me (`reviewed = yes`) | 7 / 60 (11.7%) |
| Rows not yet reviewed (`reviewed = no`) | 53 / 60 (88.3%) |
| Rows changed by me (`changed = yes`) | 3 (42.9% of reviewed rows) |

---

## Model Comparison & Evaluation Results

*Evaluation scripts are ready; results will be populated once label review is finalized and `compare.py`, `evaluate.py`, and `failure_analysis.py` are run (including optional Roman Urdu reviews in `data/roman_urdu_placeholder.csv`).*

- **Model & theme comparison (`compare.py`):** Compares `distilbert-base-uncased-finetuned-sst-2-english` (neutral threshold `0.75`) vs. `cardiffnlp/twitter-roberta-base-sentiment-latest` (accuracy, macro-F1, sec/100 reviews) AND compares `whole_review` vs. `sentence_level` theme tagging (per-theme precision, recall, F1, labeled support counts marking `< 5` as *"not reliably measured"*, overall micro/macro-F1, and sec/100 reviews) on the 60 evaluation reviews, saving results to `results/model_comparison.md`.
- **Pipeline evaluation (`evaluate.py`):** Will report sentiment accuracy, per-class precision/recall/F1, confusion matrix, multi-label theme precision/recall **with labeled support count for every theme** (marking any theme with `< 5` labeled examples as *"not reliably measured"*), threshold sensitivity tables, and Roman Urdu accuracy delta.
- **Secondary sanity check (star ratings):** Will report agreement between pipeline sentiment and Yelp star ratings across the full 2,000-row sample. **Star ratings are NOT ground truth** (e.g., 3-star reviews are often mixed or mildly negative, and some 4-star reviews complain about wait time or price).
- **Failure analysis (`failure_analysis.py`):** Will export misclassified reviews for human inspection and 5+ written failure-case explanations.

---

## Repository Files & How to Run

### Deployed Browser Static Space (`space/`)
Because free Hugging Face accounts now deploy **Static Spaces**, the browser-ready deployment lives in `space/` (zero build step, runs 100% locally in the visitor's browser via `@huggingface/transformers@4.3.2` in a Web Worker):
- `space/index.html`, `space/app.js`, `space/worker.js`, `space/style.css` — Client-side UI + Web Worker running quantized ONNX models (`Xenova/distilbert-base-uncased-finetuned-sst-2-english` `q8` ~65.1 MB + `Xenova/all-MiniLM-L6-v2` `q8` ~22.6 MB; both Apache 2.0), pinned `papaparse@5.7.1`, and pinned `chart.js@4.6.3`.
- `space/themes.json` — **Single source of truth** loaded by BOTH the Python pipeline (`pipeline/config.py`) and `space/app.js` / `space/worker.js` so thresholds, theme descriptions, delivery regex, wait-time masking, language/restaurant heuristics, and `DEFAULT_MAX_ROWS = 500` cannot drift.
- `space/demo_150.csv` — 150-review demo sample with **SIMULATED** `date` and `branch` columns.
- `space/README.md` — Hugging Face Static Space YAML header (`sdk: static`, `app_file: index.html`) and browser model card.
- `tests/run_static_space_playwright.py` — Headless Chrome E2E verification for `space/`.

### Core Python Reference App & Pipeline
- `app.py` — Gradio web interface (models loaded once at startup, progress bar + ETA, Fix-First table, Plotly charts, CSV download).
- `pipeline/validate.py` — CSV loader, schema/encoding validation, `DEFAULT_MAX_ROWS = 500` cap, non-English heuristic warning.
- `pipeline/sentiment.py` — Batched CPU sentiment inference with 256-token head+tail truncation and ETA reporting.
- `pipeline/themes.py` — Multi-label theme tagging (`whole_review` and `sentence_level` with hybrid delivery rule + wait-time masking).
- `pipeline/summary.py` — Non-generative Fix-First ranking, severity flags (`Serious`, `Serious (low volume)`, `Too few to judge`), quotes, and Plotly charts.
- `build_data.py` — Streams 20,000 rows from `Yelp/yelp_review_full` and builds `data/reviews_sample.csv`, `data/demo_150.csv`, `data/stress_5000.csv`, `data/to_label.csv`, and `data/roman_urdu_placeholder.csv`.

### Evaluation, Comparison & Tests
- `compare.py` — Compares both sentiment models (`distilbert-base-uncased-finetuned-sst-2-english` vs. `cardiffnlp/twitter-roberta-base-sentiment-latest`) and both theme methods (`whole_review` vs. `sentence_level`) on `data/to_label.csv` → writes `results/model_comparison.md`.
- `evaluate.py` — Evaluates the final pipeline (`max_rows=None`) on `data/to_label.csv` (and optional `data/roman_urdu_placeholder.csv`), including confusion matrix, per-theme support & `"not reliably measured"` flags (`< 5` examples), threshold sensitivity tables (sensitivity only), and optional star-rating sanity check → writes `results/eval.md`.
- `failure_analysis.py` — Exports all misclassified sentiment and theme cases with confidence/similarity scores → writes `results/failures.md`.
- `tests/run_edge_case_tests.py` — Runs 8 edge-case & scale tests (empty CSV, header-only, missing column, `"text"` alias, CP1252 encoding, 500-word review, 5,000-row 500-cap test, blank/duplicate rows) → writes `results/edge_case_tests.md`.
- `tests/run_ui_playwright.py` — Headless Playwright E2E browser test suite covering landing, demo button, progress/ETA, table, charts, CSV download, real upload, and bad-file upload → saves screenshots to `results/screenshots/`.
- `tests/fixtures/` — Synthetic **FAKE** labeled CSVs used strictly to smoke-test `evaluate.py`, `failure_analysis.py`, and bad-label error handling (not derived from `data/to_label.csv`).

### Running Locally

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

### Running Evaluation & Test Scripts

```bash
# Once label review in data/to_label.csv (and optionally data/roman_urdu_placeholder.csv) is ready:
python compare.py
python evaluate.py
python failure_analysis.py

# Edge-case & scale tests (writes results/edge_case_tests.md):
python tests/run_edge_case_tests.py

# Optional smoke test on synthetic fake fixtures (writes to a custom output path):
python evaluate.py --labels tests/fixtures/fake_labeled_sample.csv --roman-urdu tests/fixtures/fake_roman_urdu.csv --skip-star-check --out results/eval_fake.md
python failure_analysis.py --labels tests/fixtures/fake_labeled_sample.csv --out results/failures_fake.md

# Serve the browser-only Static Space locally:
python -m http.server 8765 --directory space --bind 127.0.0.1
# Open http://127.0.0.1:8765/ in your browser

# Headless Chrome E2E test for the Static Space:
python tests/run_static_space_playwright.py --url http://127.0.0.1:8765/

# Headless Playwright UI test for the local Gradio app (run while `python app.py` is running on port 7860,
# using a separate environment with `playwright` installed so requirements.txt stays clean):
python tests/run_ui_playwright.py --url http://127.0.0.1:7860
```

No API keys, tokens, or custom wheel index URLs are required. `requirements.txt` installs directly from standard PyPI for both local development and Hugging Face Spaces deployment.

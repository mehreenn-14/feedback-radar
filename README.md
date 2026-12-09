# Feedback Radar

**Live Demo (Hugging Face Static Space):** https://huggingface.co/spaces/mehreen14/feedback-radar

**Feedback Radar** turns a CSV file of restaurant customer reviews into sentiment labels, recurring operational themes, interactive charts, and a plain-English **"What to Fix First"** priority list — running with **zero paid APIs, zero tokens or secrets, and free CPU / in-browser compute only**.

Designed for a non-technical restaurant owner who wants clear answers to three questions:
1. What do customers love?
2. What are customers angry about?
3. What should I fix first?

---

## Architecture: Two-Tier Setup (Python Reference + Static Browser Space)

| Layer | Location | Role |
| :--- | :--- | :--- |
| **Deployed Static Space** | [`space/`](space/) → [Live Space (`mehreen14/feedback-radar`)](https://huggingface.co/spaces/mehreen14/feedback-radar) | Runs **100% locally in the visitor's browser** using `@huggingface/transformers@4.3.2` (quantized ONNX `q8` weights in a Web Worker), `papaparse@5.7.1`, and `chart.js@4.6.3`. No backend server, no build step, and no customer reviews ever leave the user's device. |
| **Python Reference & Evaluation Pipeline** | `app.py`, `pipeline/`, `build_data.py`, `compare.py`, `evaluate.py`, `failure_analysis.py`, `tests/` | Reproducible CPU reference implementation (PyTorch + Hugging Face `transformers` + `sentence-transformers` + Gradio) used for data preparation, two-model and two-method comparison, evaluation, failure export, and automated Python-vs-browser parity testing. |
| **Single Source of Truth** | `space/themes.json` (loaded by `pipeline/config.py`, `space/app.js`, and `space/worker.js`) | Stores all shared model IDs, thresholds, theme descriptions, delivery keyword rules, wait-time masking words, language heuristics, accepted column aliases, and `default_max_rows = 500` so the Python reference and browser app cannot drift. |

> **Why a Static Space instead of a Gradio Space?** Hugging Face now restricts Gradio Spaces for new free accounts (see the [Hugging Face Spaces Overview](https://huggingface.co/docs/hub/en/spaces-overview)). To keep Feedback Radar deployable on a free account with zero backend cost, the deployed app in `space/` is a self-contained **Static Space** (`sdk: static`, `app_file: index.html`) that executes quantized ONNX models directly in the browser, while the Python/Gradio pipeline stays in the repo as the reference and evaluation harness.

---

## How the 4-Stage Pipeline Works

1. **Input & Validation (`pipeline/validate.py` / `space/app.js`)** — Accepts a CSV with a review column (`review`, `text`, `comment`, `reviews`, `feedback`, etc.) and optional `date`, `rating`, and `branch` columns. Rejects empty files, header-only files, and missing review columns with clear messages (clearing any prior results); drops blank rows; auto-decodes UTF-8 or CP1252; warns when a file looks mostly non-English; and caps interactive runs at `DEFAULT_MAX_ROWS = 500` (reproducible random sample, displaying *"Analysed a random sample of 500 of N reviews"*), while keeping `max_rows=None` available for `compare.py` and `evaluate.py`.
2. **Sentiment Classification (`pipeline/sentiment.py` / `space/worker.js`)** — Loads the sentiment model **once** (never per click) and runs batched inference with a progress bar and ETA. Long reviews are truncated to **256 tokens using head+tail truncation** (first 127 + last 127 content tokens + 2 special tokens) so opening context and closing verdicts are both preserved.
   - **Deployed model:** `distilbert-base-uncased-finetuned-sst-2-english` (browser ONNX `q8`: `Xenova/distilbert-base-uncased-finetuned-sst-2-english`), mapping low-confidence predictions (`max_prob < 0.75`) to `"neutral"` to align the binary classifier with the 3-class evaluation schema.
   - **Comparison model (`compare.py`):** `cardiffnlp/twitter-roberta-base-sentiment-latest` (native 3-class `negative` / `neutral` / `positive`).
3. **Theme Tagging (`pipeline/themes.py` / `space/worker.js`)** — Uses a **different technique** from sentiment: dense sentence embeddings (`sentence-transformers/all-MiniLM-L6-v2`, browser ONNX `q8`: `Xenova/all-MiniLM-L6-v2`) with multi-label cosine similarity against 7 operational theme descriptions (`food quality`, `delivery`, `price`, `staff`, `cleanliness`, `order accuracy`, `wait time`).
   - **Deployed method (`sentence_level`):** Splits each review into sentences with a rule-based regex splitter, embeds unique sentences in batches (cached in memory), and assigns a theme if **any** sentence matches:
     - **Standard themes (`food quality`, `price`, `staff`, `cleanliness`, `order accuracy`, `wait time`):** cosine similarity `>= 0.45`.
     - **Delivery & Takeout (hybrid rule):** sentence matches contextual `DELIVERY_KEYWORDS` **and** cosine similarity `>= 0.15`.
     - **Wait Time masking:** replaces `"wait staff"`, `"waiter"`, `"waitress"`, `"waiters"`, `"waitresses"` with `"staff"` before scoring `wait time` so staff titles do not trigger wait complaints.
   - **Comparison method (`whole_review`, `compare.py`):** Embeds the full review into one vector and matches at cosine similarity `>= 0.35`.
4. **Non-Generative Summary & Charts (`pipeline/summary.py` / `space/app.js`)** — No generative LLM. Ranks themes by **negative mention count** (`negative share × volume`, ties broken by `% negative`) as **Fix First**, shows `% Negative` beside `Mentions`, flags themes with `>= 5` mentions and `> 50%` negative as **`Serious`** (or **`Serious (low volume)`** when mentions `< max(10, 3% of reviews)`), marks themes with `< 5` mentions as **`Too few to judge`**, displays the 2–3 most negative quotes with the theme-triggering sentence, builds a deterministic plain-English summary, renders sentiment-by-theme and optional monthly trend charts, and exports per-review results to `feedback_radar_results.csv`.

### Threshold & Description Methodology (No Test-Set Leakage)
- All thresholds (`whole_review = 0.35`, `sentence_level = 0.45`, `delivery_hybrid = 0.15`, `distilbert_neutral = 0.75`), the hybrid delivery rule, and wait-time masking were fixed from **unlabeled data only** (`data/reviews_sample.csv`). **None of the 60 evaluation reviews in `data/to_label.csv` were used to tune any threshold.**
- The 7 theme anchor descriptions were **not** fixed up front: they were refined once after inspecting **30 unlabeled reviews** from `data/reviews_sample.csv` (15 random `order accuracy` matches and 15 random `staff` matches) while keeping thresholds constant.

| Theme | Anchor Description (`space/themes.json`) |
| :--- | :--- |
| `food quality` | *"The restaurant food quality, taste, flavor, freshness, portion size, delicious or bland and overcooked dishes."* |
| `price` | *"Restaurant prices, cost, bill, expensive or overpriced menu, cheap affordable food, and value for money."* |
| `staff` | *"Waiter, waitress, server, and restaurant service quality: friendly, polite, attentive, or rude and unhelpful staff."* |
| `wait time` | *"Restaurant wait time, slow service, waiting forever for a table or food, long line, or quick prompt seating."* |
| `delivery` | *"Restaurant food delivery, takeout, to-go order, carryout, delivery driver, packaging, and online ordering."* |
| `cleanliness` | *"Restaurant cleanliness, dirty tables, filthy bathrooms, hygiene, sanitary conditions, bugs, or clean dining room."* |
| `order accuracy` | *"Wrong item brought out, missing items, forgot part of the order, mixed up orders, incorrect substitution, or order mistake."* |

---

## Models & Dataset Credits (Verified Licenses)

Every license below was verified directly from its Hugging Face model or dataset card:

| Component | Artifact | Quantized Browser Size | License | Role |
| :--- | :--- | ---: | :--- | :--- |
| Sentiment (deployed, Python) | [`distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert-base-uncased-finetuned-sst-2-english) | — | **Apache 2.0** (`apache-2.0`) | Reference FP32 sentiment model (`max_prob < 0.75 -> neutral`) |
| Sentiment (deployed, browser ONNX) | [`Xenova/distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/Xenova/distilbert-base-uncased-finetuned-sst-2-english) | ~65.1 MB (`q8`) | **Apache 2.0** (inherited from base model) | Client-side browser sentiment inference |
| Sentiment (comparison baseline) | [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) | — | **CC BY 4.0** (`cc-by-4.0`) | 3-class comparison model in `compare.py` and `results/eval.md` |
| Theme embeddings (Python) | [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | — | **Apache 2.0** (`apache-2.0`) | Reference FP32 sentence embeddings |
| Theme embeddings (browser ONNX) | [`Xenova/all-MiniLM-L6-v2`](https://huggingface.co/Xenova/all-MiniLM-L6-v2) | ~22.6 MB (`q8`) | **Apache 2.0** (`apache-2.0`) | Client-side browser sentence embeddings |
| Review dataset | [`Yelp/yelp_review_full`](https://huggingface.co/datasets/Yelp/yelp_review_full) | — | **Yelp Dataset License** ([Yelp Dataset Agreement](https://s3-media3.fl.yelpcdn.com/assets/srv0/engineering_pages/bea5c1e92bf3/assets/vendor/yelp-dataset-agreement.pdf)) | Source review text for demo & evaluation samples (**non-commercial, educational use only**) |

---

## Data Preparation (`build_data.py`)

- **Streaming slice only:** Streamed the first **20,000 rows** of `Yelp/yelp_review_full` (`split="train"`, `streaming=True`; never downloaded all 650k rows), mapping `text -> review` and `label + 1 -> rating` (`1–5` stars) into `data/yelp_slice.csv`.
- **Tightened restaurant filter:** Dropped reviews `< 5` words (`20,000 -> 19,880`), then required at least **2 distinct `RESTAURANT_KEYWORDS` groups** and excluded obvious non-restaurant terms (`NON_RESTAURANT_KEYWORDS`: barber, salon, haircut, dentist, doctor, airport, gym, mechanic, car wash, hotel room, apartment, etc.): `19,880 -> 10,918` (`8,962` removed).
- **PII scan:** Dropped **67** reviews matching email (`0`), phone number (`3`), or URL (`65`) regex patterns (`10,918 -> 10,851` clean restaurant reviews).
- **Delivery / takeout coverage:** Contextual `DELIVERY_KEYWORDS` matching guaranteed **233 delivery/takeout reviews** inside `data/reviews_sample.csv` (`2,000` reviews, balanced `400` per star `1–5`, plus `20` long reviews `>= 500` words to test truncation).
- **Demo files (SIMULATED metadata):** `data/reviews_sample.csv` and `data/demo_150.csv` (copied to `space/demo_150.csv`, `150` balanced reviews with `20` delivery/takeout reviews) include **SIMULATED** `date` (`2025-01-01` to `2025-12-31`) and `branch` (`Downtown`, `Midtown`, `Westside`) columns, explicitly labeled as simulated in both the app and this README.
- **Scale & stretch files:** `data/stress_5000.csv` (`5,000` rows for scale testing) and `data/roman_urdu_placeholder.csv` (`25` human-authored Roman Urdu / mixed-language reviews with `review,true_sentiment` labels: `9` positive, `13` negative, `3` neutral).

---

## How the Evaluation Labels Were Made

The evaluation labels for the 60 reviews in `data/to_label.csv` (tracked in `data/labels_review.csv` and `data/labeling_sheet.xlsx`, with Yelp star ratings hidden) were **first drafted by an AI assistant, then reviewed and corrected by me**.

| Review Status (`data/labels_review.csv` & `data/labeling_sheet.xlsx`) | Count |
| :--- | ---: |
| Total evaluation reviews | 60 |
| Rows reviewed by me (`reviewed = yes`) | **60 / 60 (100.0%)** |
| Rows not yet reviewed (`reviewed = no`) | 0 / 60 (0.0%) |
| Rows changed by me (`changed = yes`) | 3 (5.0% of reviewed rows) |

---

## Model & Theme Method Comparison (`results/model_comparison.md`)

Evaluated on all **60** reviews in `data/to_label.csv` (`max_rows=None`, local CPU, 256-token head+tail truncation):

### 1. Sentiment Model Comparison

| Model | Label Handling | Accuracy | Macro-F1 | Sec / 100 Reviews (Local CPU) |
| :--- | :--- | ---: | ---: | ---: |
| `distilbert-base-uncased-finetuned-sst-2-english` *(selected)* | `max_prob < 0.75 -> neutral` | **0.800** | 0.577 | **19.61s** |
| `cardiffnlp/twitter-roberta-base-sentiment-latest` | native 3-class | 0.750 | **0.588** | 44.17s |

**Selection rationale:** Macro-F1 is within `1.1` points (`0.577` vs. `0.588`), while DistilBERT SST-2 scores **+5.0 points higher in accuracy** (`0.800` vs. `0.750`), runs **2.25× faster** on CPU, and is roughly half the quantized browser download size (~65.1 MB ONNX `q8` under Apache 2.0).

### 2. Theme Method Comparison (`whole_review` vs. `sentence_level`)

| Method | Threshold | Micro-P | Micro-R | Micro-F1 | Macro-F1 (support >= 5) | Sec / 100 Reviews (Local CPU) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `whole_review` | `0.35` | 0.758 | 0.522 | 0.618 | 0.399 | 10.71s |
| `sentence_level` *(selected)* | `0.45` (delivery hybrid `0.15`, wait masked) | **0.830** | 0.319 | 0.461 | **0.432** | **9.65s** |

| Theme | Support | `whole_review` P / R / F1 | `sentence_level` P / R / F1 | Note |
| :--- | ---: | :--- | :--- | :--- |
| `food quality` | 54 | 0.957 / 0.815 / 0.880 | 0.933 / 0.259 / 0.406 | |
| `delivery` | 3 | 0.429 / 1.000 / 0.600 | 0.333 / 1.000 / 0.500 | *not reliably measured* |
| `price` | 23 | 0.500 / 0.435 / 0.465 | 0.857 / 0.261 / 0.400 | |
| `staff` | 33 | 0.917 / 0.333 / 0.489 | 1.000 / 0.364 / 0.533 | |
| `cleanliness` | 6 | 1.000 / 0.167 / 0.286 | 1.000 / 0.167 / 0.286 | |
| `order accuracy` | 5 | 0.000 / 0.000 / 0.000 | 1.000 / 0.200 / 0.333 | |
| `wait time` | 14 | 0.375 / 0.214 / 0.273 | 0.875 / 0.500 / 0.636 | |

**Selection rationale:** `sentence_level` wins on Macro-F1 across themes with `>= 5` examples (`0.432` vs. `0.399`), improves precision across non-food operational themes (`order accuracy` `0.000 -> 0.333`, `wait time` `0.273 -> 0.636`, `staff` `0.489 -> 0.533`), runs slightly faster (`9.65s` vs. `10.71s / 100`), and lets the UI show the exact triggering sentence in customer quotes.

---

## Evaluation Results (Both Pipelines) & Parity

### A. Python Reference Pipeline (`results/eval.md`, `N = 60` English + `N = 25` Roman Urdu)
*(Reference FP32 evaluation using the selected `distilbert-base-uncased-finetuned-sst-2-english` + `sentence_level` `all-MiniLM-L6-v2`; full comparison against `cardiffnlp/twitter-roberta-base-sentiment-latest` is in `results/model_comparison.md`.)*

- **Sentiment (`N = 60` English):** Accuracy = **0.800** (48/60) | Macro-F1 = **0.577**

| Class | Support | Precision | Recall | F1 | | True \ Pred | neg | neu | pos |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: | ---: |
| negative | 21 | 0.800 | 0.952 | 0.870 | | **negative** | 20 | 0 | 1 |
| neutral | 8 | 0.000 | 0.000 | 0.000 | | **neutral** | 3 | 0 | 5 |
| positive | 31 | 0.824 | 0.903 | 0.862 | | **positive** | 2 | 1 | 28 |

- **Themes (`sentence_level`, FP32):** Micro P / R / F1 = `0.830 / 0.319 / 0.461` | Macro-F1 (support `>= 5`, 6/7 themes) = **0.432** (per-theme breakdown in the table above; full threshold sensitivity tables for `0.35–0.55` theme threshold and `0.60–0.90` DistilBERT neutral threshold are in `results/eval.md` — sensitivity only, not used for tuning).
- **Secondary star-rating sanity check:** Supported in `evaluate.py` (omitted when run with `--skip-star-check`). Star ratings are **not** ground truth (3-star reviews are often mixed, and 4-star reviews frequently complain about price or wait time).

### B. Deployed Browser ONNX Pipeline (`results/eval_browser.md`, `N = 60` English + `N = 25` Roman Urdu)
*(Evaluated directly through headless Chrome on `space/index.html` running `Xenova/distilbert-base-uncased-finetuned-sst-2-english` `q8` + `Xenova/all-MiniLM-L6-v2` `q8`.)*

- **Sentiment (`N = 60` English):** Accuracy = **0.800** (48/60) | Macro-F1 = **0.573**

| Class | Support | Precision | Recall | F1 | | True \ Pred | neg | neu | pos |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: | ---: |
| negative | 21 | 0.800 | 0.952 | 0.870 | | **negative** | 20 | 0 | 1 |
| neutral | 8 | 0.000 | 0.000 | 0.000 | | **neutral** | 2 | 0 | 6 |
| positive | 31 | 0.800 | 0.903 | 0.848 | | **positive** | 3 | 0 | 28 |

- **Themes (`sentence_level`, ONNX `q8`):** Micro P / R / F1 = `0.804 / 0.297 / 0.434` | Macro-F1 (support `>= 5`, 6/7 themes) = **0.400**

| Theme | Support | Predicted | Precision | Recall | F1 | Reliability |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `food quality` | 54 | 14 | 0.929 | 0.241 | 0.382 | |
| `delivery` | 3 | 9 | 0.333 | 1.000 | 0.500 | *not reliably measured* |
| `price` | 23 | 7 | 0.857 | 0.261 | 0.400 | |
| `staff` | 33 | 12 | 1.000 | 0.364 | 0.533 | |
| `cleanliness` | 6 | 2 | 0.500 | 0.167 | 0.250 | |
| `order accuracy` | 5 | 1 | 1.000 | 0.200 | 0.333 | |
| `wait time` | 14 | 6 | 0.833 | 0.357 | 0.500 | |

### C. Roman Urdu / Mixed-Language Stretch Evaluation (`data/roman_urdu_placeholder.csv`, `N = 25`)
Evaluated on **25 human-authored Roman Urdu / mixed-language reviews** (`9` positive, `13` negative, `3` neutral):

| Pipeline | English Accuracy (60) | Roman Urdu Accuracy (25) | Accuracy Delta | Roman Urdu Macro-F1 | Non-English Warning Triggered |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Python FP32 (`results/eval.md`) | 0.800 | **0.520** (13/25) | **-0.280** | 0.284 (-0.293) | **Yes** (`88%` flagged) |
| Browser ONNX `q8` (`results/eval_browser.md`) | 0.800 | **0.520** (13/25) | **-0.280** | 0.284 (-0.289) | **Yes** (`88%` flagged) |

- **Python vs. Browser parity on Roman Urdu:** **25 / 25 (100.0%)** (`4.11s` browser runtime, `16.44s / 100`).
- **Observed failure pattern:** Because DistilBERT SST-2 is trained on English, it predicts `negative` on `22 / 25` Roman Urdu reviews — misclassifying **8 of 9 positive** Roman Urdu reviews as negative (positive recall `0.111`, F1 `0.167`). This empirically confirms why the UI displays both a permanent English-only notice and an automatic non-English warning (`88%` flagged).

### D. Python FP32 vs. Browser ONNX `q8` Parity (`results/eval_browser.md`)
Comparing the Python FP32 DistilBERT + MiniLM pipeline directly against the deployed browser ONNX `q8` pipeline on the exact same reviews:

- **Sentiment agreement:** `to_label.csv` **58 / 60 (96.67%)** · `demo_150.csv` **144 / 150 (96.00%)** · Combined **202 / 210 (96.19%)** *(exceeds the 95% parity bar; the 8 differing reviews are quantization boundary flips near the `0.75` neutral cutoff)*.

| Theme | `to_label.csv` (60) | `demo_150.csv` (150) | Combined (210) |
| :--- | ---: | ---: | ---: |
| `food quality` | 55/60 (91.7%) | 138/150 (92.0%) | 193/210 (91.9%) |
| `delivery` | 60/60 (100.0%) | 150/150 (100.0%) | 210/210 (100.0%) |
| `price` | 60/60 (100.0%) | 146/150 (97.3%) | 206/210 (98.1%) |
| `staff` | 60/60 (100.0%) | 148/150 (98.7%) | 208/210 (99.0%) |
| `cleanliness` | 59/60 (98.3%) | 149/150 (99.3%) | 208/210 (99.0%) |
| `order accuracy` | 60/60 (100.0%) | 149/150 (99.3%) | 209/210 (99.5%) |
| `wait time` | 58/60 (96.7%) | 142/150 (94.7%) | 200/210 (95.2%) |

---

## Edge-Case, Scale & Timing Results (Local Measurements)

> All timings below were measured **locally** on a 2-physical-core / 4-thread laptop CPU. Both apps display a live timing line after each run so you can re-measure on your own hardware or the live Space.

| Test Case | Python (`results/edge_case_tests.md`) | Deployed Browser (`results/edge_case_tests_browser.md`) |
| :--- | :--- | :--- |
| 1. Empty CSV (0 bytes) | **PASS** — clean error (`0.000s`) | **PASS** — clean error, old results cleared (`0.39s`) |
| 2. Header-only CSV (0 rows) | **PASS** — clean error (`0.004s`) | **PASS** — clean error, old results cleared (`0.36s`) |
| 3. Missing review column | **PASS** — lists expected & found columns (`0.002s`) | **PASS** — lists expected & found columns, clears old results (`0.56s`) |
| 4. Alternate column (`"text"`) | **PASS** — normalized to `review`, date parsed (`0.32s`) | **PASS** — normalized to `review`, trend chart rendered (`0.13s`) |
| 5. Non-UTF-8 / accented CP1252 | **PASS** — auto-decoded CP1252 (`0.24s`) | **PASS** — auto-decoded CP1252, **no** false non-English warning (`0.41s`) |
| 6. Long review (508 words) | **PASS** — truncated to 256 tokens start+end (`1.45s`) | **PASS** — truncated to 256 tokens start+end (`0.85s`) |
| 7. 5,000-row file (`stress_5000.csv`) | **PASS** — 500-row cap notice (`323.81s`, RoBERTa) | **PASS** — 500-row cap notice (`314.46s`, `62.89s/100`) |
| 8. Blank & duplicate rows | **PASS** — blank dropped, duplicates kept (`0.32s`) | **PASS** — `Skipped 1 blank review row(s).`, 4 valid rows (`0.26s`) |

- **Browser first-load & demo timings (local Chrome):** one-time model download `87.72 MB` (`28.2s` warm CDN / `174.1s` cold, cached thereafter); `demo_150.csv` (150 rows): `99–113s` (`66–75s / 100 reviews`, `0` console errors, `0` page errors).
- **256-token head+tail vs. 512-token agreement on `reviews_sample.csv` (`N = 2,000`):** `1,982 / 2,000` (**99.10%** overall; `95.12%` on the 369 truncated reviews).

---

## Known Limitations

- **Small evaluation set:** 60 evaluation reviews (AI-drafted and 100% reviewed by the author) produce wide confidence intervals; metrics should be treated as directional rather than definitive.
- **Rare themes have low support:** `delivery` has only `3` positive examples in `data/to_label.csv` (*not reliably measured*), and `order accuracy` (`5`) and `cleanliness` (`6`) are also small.
- **English-only models (verified empirically on Roman Urdu):** Both DistilBERT SST-2 and `all-MiniLM-L6-v2` are English models. On our 25-review Roman Urdu set, accuracy drops by **28.0 points** (`0.800 -> 0.520`, Macro-F1 `0.573 -> 0.284`), with `8 / 9` positive Roman Urdu reviews misclassified as negative. The UI shows a permanent language notice and automatically warns when a file appears mostly non-English (`88%` flagged on the Roman Urdu set).
- **Neutral sensitivity on binary DistilBERT:** Because SST-2 is sharply confident, few reviews fall below `max_prob < 0.75`, giving `0.000` neutral recall on the 8 neutral reviews (though overall accuracy is `0.800`).
- **Simulated demo metadata:** `date` and `branch` columns in `data/reviews_sample.csv` and `demo_150.csv` are **SIMULATED** for UI demonstration only.
- **Yelp dine-in skew:** `Yelp/yelp_review_full` largely reflects dine-in visits and predates modern third-party delivery apps; delivery/takeout reviews had to be oversampled to ensure coverage.
- **Truncation & quote context:** Reviews over 256 tokens use head+tail truncation (middle details can be omitted), and negative quotes display the sentence that triggered the theme inside an overall-negative review (which can occasionally look neutral on its own).

---

## Bias & Misuse Risks

- **Pretrained corpus bias:** Social-media and web-trained models can carry regional, dialect, or cultural biases and may score informal English or non-Western cuisine terms inconsistently.
- **Do not use for punitive HR decisions:** Automated sentiment and theme scores are meant to highlight operational patterns worth reading directly — **never** use automated scores alone to fire, discipline, or penalize individual staff members.
- **Privacy:** In the deployed browser Space, all CSV parsing and model inference run locally inside the user's browser; no reviews are sent to any server. Demo reviews from Yelp were pre-filtered with regex PII checks (`67` reviews containing emails, phone numbers, or URLs dropped).

---

## How to Run Locally

### 1. Run the Deployed Static Browser App (`space/`)

```bash
python -m http.server 8765 --directory space --bind 127.0.0.1
# Open http://127.0.0.1:8765/ in Chrome, Edge, or Firefox
```

### 2. Run the Python Reference App & Evaluation Scripts

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python build_data.py
python app.py

# Comparison, evaluation, failure export & edge-case tests:
python compare.py
python evaluate.py --skip-star-check
python failure_analysis.py
python tests/run_edge_case_tests.py

# Headless Chrome browser evaluation & parity (run Playwright in a separate venv so requirements.txt stays clean):
python tests/run_browser_eval.py --phase browser
python tests/run_browser_eval.py --phase parity-eval
```

No API keys, tokens, or custom wheel URLs are required. `requirements.txt` installs directly from standard PyPI.

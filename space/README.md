---
title: Feedback Radar
emoji: 🍽️
colorFrom: red
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
---

# Feedback Radar (Static Browser Space)

**Feedback Radar** turns a CSV of restaurant customer reviews into sentiment labels, recurring operational themes, interactive charts, and a plain-English **"What to Fix First"** action plan — running **100% locally in your browser** via [Transformers.js](https://huggingface.co/docs/transformers.js) (no backend server, no paid APIs, and no customer reviews ever uploaded).

## Models, ONNX Weights & Licenses

All licenses and quantized ONNX file sizes were verified directly from the Hugging Face Hub:

| Component | Model (ONNX Repo) | Quantized Size (`q8`) | License | Role |
| :--- | :--- | ---: | :--- | :--- |
| Sentiment | [`Xenova/distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/Xenova/distilbert-base-uncased-finetuned-sst-2-english) | ~65.1 MB | **Apache 2.0** (inherited from `distilbert-base-uncased-finetuned-sst-2-english`) | Binary SST-2 classifier with `max_prob < 0.75 -> neutral` and 256-token head+tail truncation |
| Theme Embeddings | [`Xenova/all-MiniLM-L6-v2`](https://huggingface.co/Xenova/all-MiniLM-L6-v2) | ~22.6 MB | **Apache 2.0** (`apache-2.0`) | Sentence-level theme matching (`>= 0.45` std, hybrid contextual keyword + `>= 0.15` for delivery, wait-staff masking) |
| Demo Review Texts | [`Yelp/yelp_review_full`](https://huggingface.co/datasets/Yelp/yelp_review_full) | — | [Yelp Dataset Agreement](https://s3-media3.fl.yelpcdn.com/assets/srv0/engineering_pages/bea5c1e92bf3/assets/vendor/yelp-dataset-agreement.pdf) | `demo_150.csv` review text (non-commercial, educational use only; `date` & `branch` columns are **SIMULATED**) |

## Pinned Browser Libraries (No Build Step)
- `@huggingface/transformers@4.3.2` (jsDelivr CDN, loaded in `worker.js`)
- `papaparse@5.7.1` (jsDelivr CDN, CSV parsing)
- `chart.js@4.6.3` (jsDelivr CDN, interactive charts)

## Measured Browser Timings (Local Headless Chrome)

Measured locally in headless Chrome (`127.0.0.1`, fresh browser cache, 2-physical-core laptop CPU):
- **One-time model download size:** **~87.7 MB** (`Xenova/distilbert-base-uncased-finetuned-sst-2-english` `q8` ~65.1 MB + `Xenova/all-MiniLM-L6-v2` `q8` ~22.6 MB; cached by the browser after first visit).
- **First-visit model download + initialization time:** **174.1s** (depends on internet speed; `0.0s` on subsequent runs in the same session, and instant cache load on return visits).
- **Demo analysis (`demo_150.csv`, 150 reviews, 256-token head+tail, `sentence_level`):** **99.32s** (**66.22s per 100 reviews** — sentiment `70.30s`, themes `29.02s`).
- **Cached small upload (6 reviews):** **0.38s** (`6.28s / 100 reviews`, `models reused from cache`).

## Known Limitations
- **English-only models:** Accuracy on Urdu and Roman Urdu reviews is lower (the app displays a language notice and warns automatically when an uploaded CSV appears mostly non-English).
- **One-time model download:** On the first visit, the browser downloads ~88 MB of quantized ONNX weights and caches them locally for instant reuse on subsequent visits.
- **Row cap:** Files larger than `500` reviews analyse a reproducible random sample of `500` rows for fast browser turnaround.
- **Responsible use:** Automated review summaries should guide operational follow-up — never use automated sentiment scores alone to discipline or penalize individual staff members.

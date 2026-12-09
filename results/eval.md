# Pipeline Evaluation Report

- **Labeled dataset:** `data\to_label.csv` (**60** reviews, full file `max_rows=None`)
- **Sentiment model:** `distilbert-base-uncased-finetuned-sst-2-english` (256-token head+tail truncation, `12.92s` local CPU)
- **Theme method:** `sentence_level` (`sentence-transformers/all-MiniLM-L6-v2`, standard threshold `0.45`, delivery hybrid `0.15`, wait-time masked, `5.51s` local CPU)
- **Label provenance & leakage disclosure:** Evaluation labels in `data\to_label.csv` were first drafted by an AI assistant, then reviewed and corrected by the author (`60 / 60` reviewed, `3` changed). **No threshold was tuned on these labels.** Sensitivity tables below are for post-hoc transparency only.

---

## 1. Sentiment Evaluation (English Labeled Set)

- **Accuracy:** **0.800** (48/60)
- **Macro-F1:** **0.577**

### Per-Class Precision, Recall & F1

| Class | Support | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: |
| negative | 21 | 0.800 | 0.952 | 0.870 |
| neutral | 8 | 0.000 | 0.000 | 0.000 |
| positive | 31 | 0.824 | 0.903 | 0.862 |

### Confusion Matrix (Rows = True, Columns = Predicted)

| True \ Predicted | negative | neutral | positive |
| :--- | ---: | ---: | ---: |
| **negative** | 20 | 0 | 1 |
| **neutral** | 3 | 0 | 5 |
| **positive** | 2 | 1 | 28 |

---

## 2. Theme Evaluation (Multi-Label)

- **Micro Precision / Recall / F1:** `0.830` / `0.319` / **0.461**
- **Macro-F1 (themes with support >= 5, 6/7 themes):** **0.432**

| Theme | Support | Predicted | Precision | Recall | F1 | Reliability |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| food quality | 54 | 15 | 0.933 | 0.259 | 0.406 |  |
| delivery | 3 | 9 | 0.333 | 1.000 | 0.500 | not reliably measured |
| price | 23 | 7 | 0.857 | 0.261 | 0.400 |  |
| staff | 33 | 12 | 1.000 | 0.364 | 0.533 |  |
| cleanliness | 6 | 1 | 1.000 | 0.167 | 0.286 |  |
| order accuracy | 5 | 1 | 1.000 | 0.200 | 0.333 |  |
| wait time | 14 | 8 | 0.875 | 0.500 | 0.636 |  |

---

## 3. Threshold Sensitivity Tables (Sensitivity Only — NOT Used for Tuning)

> **Note:** Both `SENTENCE_SIMILARITY_THRESHOLD = 0.45` and `DISTILBERT_NEUTRAL_THRESHOLD = 0.75` were chosen up front without looking at these labels. The tables below show sensitivity only.

### 3a. Theme Similarity Threshold Sensitivity (`sentence_level`, delivery hybrid fixed at `0.15`)

| Threshold | Micro-P | Micro-R | Micro-F1 | Macro-F1 (support >= 5) | Note |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 0.35 | 0.703 | 0.754 | 0.727 | 0.623 |  |
| 0.40 | 0.761 | 0.507 | 0.609 | 0.498 |  |
| 0.45 | 0.830 | 0.319 | 0.461 | 0.432 | **upfront default** |
| 0.50 | 0.786 | 0.159 | 0.265 | 0.219 |  |
| 0.55 | 0.684 | 0.094 | 0.166 | 0.129 |  |

### 3b. DistilBERT Neutral-Confidence Threshold Sensitivity (`distilbert-base-uncased-finetuned-sst-2-english`)

| Neutral Threshold | Accuracy | Macro-F1 | Neutral Recall | Predicted Neutral | Note |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 0.60 | 0.817 | 0.583 | 0.000 | 0 |  |
| 0.65 | 0.817 | 0.583 | 0.000 | 0 |  |
| 0.75 | 0.800 | 0.577 | 0.000 | 1 | **upfront default** |
| 0.85 | 0.817 | 0.648 | 0.125 | 2 |  |
| 0.90 | 0.833 | 0.709 | 0.250 | 3 |  |

---

## 4. Roman Urdu / Mixed-Language Stretch Evaluation

Evaluated `data\roman_urdu_placeholder.csv` (**25** reviews) alongside the English labeled set:

| Dataset | Rows | Accuracy | Macro-F1 | Delta vs. English Accuracy |
| :--- | ---: | ---: | ---: | ---: |
| English (`data\to_label.csv`) | 60 | 0.800 | 0.577 | — |
| Roman Urdu / Mixed (`data\roman_urdu_placeholder.csv`) | 25 | 0.520 | 0.284 | -0.280 (Macro-F1 -0.293) |

- Automatic non-English detector: `88%` flagged non-English (UI warning triggered: **Yes**).

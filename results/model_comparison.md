# Model & Theme Method Comparison

Evaluated on hand-labeled `data\to_label_ready.csv` (full file, no row cap; local CPU timings, 256-token head+tail truncation for sentiment).

## 1. Sentiment Model Comparison

Labeled sentiment rows evaluated: **60**

| Model | Label Handling | Accuracy | Macro-F1 | Sec / 100 Reviews (Local CPU) |
| :--- | :--- | ---: | ---: | ---: |
| `distilbert-base-uncased-finetuned-sst-2-english` | max_prob < 0.75 -> neutral | 0.800 | 0.577 | 19.61s |
| `cardiffnlp/twitter-roberta-base-sentiment-latest` | native 3-class | 0.750 | 0.588 | 44.17s |

**Sentiment winner by the numbers:** `cardiffnlp/twitter-roberta-base-sentiment-latest` (Macro-F1 = **0.588**, Accuracy = **0.750**, **44.17s / 100 reviews** on local CPU).

## 2. Theme Method Comparison (`whole_review` vs. `sentence_level`)

Labeled theme rows evaluated: **60** (cold uncached local CPU timings; `sentence_level` uses threshold `0.45` for standard themes, hybrid keyword + `0.15` for `delivery`, and wait-staff masking for `wait time`; themes with support < 5 are marked *not reliably measured*).

### Overall Theme Summary

| Method | Threshold | Micro-P | Micro-R | Micro-F1 | Macro-F1 (support >= 5) | Sec / 100 Reviews (Local CPU) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `whole_review` | 0.35 | 0.758 | 0.522 | 0.618 | 0.399 | 10.71s |
| `sentence_level` | 0.45 (delivery hybrid 0.15) | 0.830 | 0.319 | 0.461 | 0.432 | 9.65s |

### Per-Theme Precision, Recall & F1 (with Support)

| Theme | Support | whole_review P | whole_review R | whole_review F1 | sentence_level P | sentence_level R | sentence_level F1 | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| food quality | 54 | 0.957 | 0.815 | 0.880 | 0.933 | 0.259 | 0.406 |  |
| delivery | 3 | 0.429 | 1.000 | 0.600 | 0.333 | 1.000 | 0.500 | not reliably measured |
| price | 23 | 0.500 | 0.435 | 0.465 | 0.857 | 0.261 | 0.400 |  |
| staff | 33 | 0.917 | 0.333 | 0.489 | 1.000 | 0.364 | 0.533 |  |
| cleanliness | 6 | 1.000 | 0.167 | 0.286 | 1.000 | 0.167 | 0.286 |  |
| order accuracy | 5 | 0.000 | 0.000 | 0.000 | 1.000 | 0.200 | 0.333 |  |
| wait time | 14 | 0.375 | 0.214 | 0.273 | 0.875 | 0.500 | 0.636 |  |

# Edge-Case & Scale Test Results

Measured on **local CPU** (`cardiffnlp/twitter-roberta-base-sentiment-latest`, 256-token head+tail truncation; `sentence_level` theme tagging; `DEFAULT_MAX_ROWS = 500`).

| Test Case | Status | Time (Local CPU) | Actual Message / Observed Behavior |
| :--- | :--- | ---: | :--- |
| 1. Empty CSV (0 bytes) | **PASS (rejected cleanly)** | 0.000s | This file is empty. Please upload a CSV file that contains a column of customer reviews. |
| 2. Header-only CSV (0 rows) | **PASS (rejected cleanly)** | 0.004s | The CSV file has headers but 0 review rows. Please add customer reviews and try again. |
| 3. Missing review column | **PASS (rejected cleanly)** | 0.002s | Could not find a review text column. Expected a column named one of: review, text, comment, reviews, feedback. Columns found in your file: customer_id, city, rating. |
| 4. Accepted alternate column name ("text") | **PASS** | 0.32s | Accepted 'text' -> normalized to 'review' (has_date=True); rows=2, sentiments={'positive': 1, 'negative': 1}, top_theme=Staff & Service |
| 5. Non-UTF-8 file (CP1252 encoding) | **PASS** | 0.24s | Warnings: ['File was not UTF-8; automatically decoded using CP1252 encoding.', 'Language warning: about 50% of reviews in this file appear non-English (e.g., Urdu, Roman Urdu, or another language). Because the models are tuned for English, sentiment and theme accuracy may be noticeably lower.'] \| rows=2, sentiments={'positive': 1, 'negative': 1}, top_theme=Staff & Service |
| 6. Long review (508 words) | **PASS** | 1.45s | Truncated cleanly to 256 tokens (start+end preserved). Warnings: ['1 long review(s) exceed ~190 words and will be automatically truncated to 256 tokens (keeping start + end).'] \| rows=1, sentiments={'positive': 1}, top_theme=Food Quality |
| 7. 5,000-row file (data/stress_5000.csv, default 500-row cap) | **PASS** | 323.81s (64.76s / 100) | Warnings: ['Analysed a random sample of 500 of 5,000 reviews (per-run row cap: 500 for fast CPU turnaround).', '121 long review(s) exceed ~190 words and will be automatically truncated to 256 tokens (keeping start + end).'] \| rows=500, sentiments={'positive': 281, 'negative': 177, 'neutral': 42}, top_theme=Staff & Service |
| 8. Blank rows & duplicate rows | **PASS** | 0.32s | original_rows=6, blank_dropped=2, kept_including_duplicates=4. Warnings: ['Skipped 2 blank review row(s).'] \| rows=4, sentiments={'positive': 2, 'negative': 2}, top_theme=Delivery & Takeout |

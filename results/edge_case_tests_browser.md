# Browser App Edge-Case & Scale Test Results

Executed directly against `space/index.html` in **headless Chrome** (Playwright) running quantized ONNX models (`Xenova/distilbert-base-uncased-finetuned-sst-2-english` `q8` + `Xenova/all-MiniLM-L6-v2` `q8`) in a Web Worker.

| Test Case | Status | Browser Time | Actual On-Screen Message / Result |
| :--- | :--- | ---: | :--- |
| 1. Empty CSV (0 bytes) | **PASS (rejected cleanly)** | 0.39s | This file is empty. Please upload a CSV file that contains a column of customer reviews. (old_results_cleared=True) |
| 2. Header-only CSV (0 rows) | **PASS (rejected cleanly)** | 0.36s | The CSV file has headers but 0 review rows. Please add customer reviews and try again. (old_results_cleared=True) |
| 3. Missing review column | **PASS (rejected cleanly)** | 0.56s | Could not find a review text column. Expected a column named one of: review, text, comment, reviews, feedback. Columns found in your file: customer_id, city, rating. (old_results_cleared=True) |
| 4. Accepted alternate column ("text") | **PASS** | 0.13s (wall 0.63s) | rows=2, notices=[(none)]; trend_chart_visible=True |
| 5. Accented text (CP1252, no false non-English warning) | **PASS** | 0.41s (wall 0.93s) | rows=2, notices=[File was not UTF-8; automatically decoded using CP1252 encoding.]; cp1252_decoded=True, false_non_english=False |
| 6. Long review (508 words) | **PASS** | 0.85s (wall 1.34s) | rows=1, notices=[1 long review(s) exceed ~190 words and will be automatically truncated to 256 tokens (keeping start + end).]; sentiment=negative, themes=[] |
| 7. 5,000-row file (data/stress_5000.csv, 500-row cap) | **PASS** | 314.46s (wall 315.10s) | rows=500, notices=[Analysed a random sample of 500 of 5,000 reviews (per-run row cap: 500 for fast browser turnaround). \| 112 long review(s) exceed ~190 words and will be automatically truncated to 256 tokens (keeping start + end).]; row_cap_notice_verified=True |
| 8. Blank rows & duplicate rows | **PASS** | 0.26s | rows=4, notices=[Skipped 1 blank review row(s).]; blank rows dropped (empty CSV lines skipped by parser, whitespace row counted), duplicates kept cleanly |

- **Console errors:** `0`
- **Page errors:** `0`

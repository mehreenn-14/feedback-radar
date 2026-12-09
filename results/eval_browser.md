# Deployed Browser Pipeline Evaluation & Parity Report

Evaluates the **actual deployed browser app** (`space/index.html` + `space/worker.js` via headless Chrome) running quantized ONNX weights through `@huggingface/transformers@4.3.2`.

- **Sentiment model (ONNX `q8`):** `Xenova/distilbert-base-uncased-finetuned-sst-2-english` (`max_prob < 0.75 -> neutral`, 256-token head+tail truncation)
- **Theme model (ONNX `q8`):** `Xenova/all-MiniLM-L6-v2` (`sentence_level`, std `>= 0.45`, delivery hybrid `>= 0.15`, wait-time masked)
- **Browser download & speed (local Chrome):** one-time download `87.72 MB` (`firstLoad = 28.2s`); `to_label.csv` (60 rows): `38.42s` (`64.03s / 100`); `demo_150.csv` (150 rows): `113.23s` (`75.49s / 100`).
- **Label provenance & leakage note:** Evaluation labels in `data/to_label.csv` were first drafted by an AI assistant, then reviewed and corrected by the author (`60 / 60` reviewed, `3` changed). **No threshold was tuned on these labels.**

---

## 1. Browser Sentiment Evaluation (`data/to_label.csv`, `N = 60`)

- **Accuracy:** **0.800** (48/60)
- **Macro-F1:** **0.573**

### Per-Class Precision, Recall & F1

| Class | Support | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: |
| negative | 21 | 0.800 | 0.952 | 0.870 |
| neutral | 8 | 0.000 | 0.000 | 0.000 |
| positive | 31 | 0.800 | 0.903 | 0.848 |

### Confusion Matrix (Rows = True, Columns = Predicted)

| True \ Predicted | negative | neutral | positive |
| :--- | ---: | ---: | ---: |
| **negative** | 20 | 0 | 1 |
| **neutral** | 2 | 0 | 6 |
| **positive** | 3 | 0 | 28 |

---

## 2. Browser Theme Evaluation (Multi-Label, `N = 60`)

- **Micro Precision / Recall / F1:** `0.804` / `0.297` / **0.434**
- **Macro-F1 (themes with support >= 5, 6/7 themes):** **0.400**

| Theme | Support | Predicted | Precision | Recall | F1 | Reliability |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| food quality | 54 | 14 | 0.929 | 0.241 | 0.382 |  |
| delivery | 3 | 9 | 0.333 | 1.000 | 0.500 | not reliably measured |
| price | 23 | 7 | 0.857 | 0.261 | 0.400 |  |
| staff | 33 | 12 | 1.000 | 0.364 | 0.533 |  |
| cleanliness | 6 | 2 | 0.500 | 0.167 | 0.250 |  |
| order accuracy | 5 | 1 | 1.000 | 0.200 | 0.333 |  |
| wait time | 14 | 6 | 0.833 | 0.357 | 0.500 |  |

---

## 3. Python Reference vs. Browser ONNX Parity

- **Sentiment agreement on `data/to_label.csv` (60):** **58 / 60 (96.67%)**
- **Sentiment agreement on `data/demo_150.csv` (150):** **144 / 150 (96.00%)**
- **Combined sentiment agreement (210 reviews):** **202 / 210 (96.19%)**

### Per-Theme Agreement (Python FP32 vs. Browser ONNX `q8`)

| Theme | `to_label.csv` (60) Agreement | `demo_150.csv` (150) Agreement | Combined (210) Agreement |
| :--- | ---: | ---: | ---: |
| food quality | 55/60 (91.7%) | 138/150 (92.0%) | 193/210 (91.9%) |
| delivery | 60/60 (100.0%) | 150/150 (100.0%) | 210/210 (100.0%) |
| price | 60/60 (100.0%) | 146/150 (97.3%) | 206/210 (98.1%) |
| staff | 60/60 (100.0%) | 148/150 (98.7%) | 208/210 (99.0%) |
| cleanliness | 59/60 (98.3%) | 149/150 (99.3%) | 208/210 (99.0%) |
| order accuracy | 60/60 (100.0%) | 149/150 (99.3%) | 209/210 (99.5%) |
| wait time | 58/60 (96.7%) | 142/150 (94.7%) | 200/210 (95.2%) |

### Differing Reviews on `data/to_label.csv (60)` (2 sentiment diffs, 7 theme-only diffs)

| ID | Diff Type | Python Sentiment | Browser Sentiment | Python Themes | Browser Themes | Review Preview |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| R002 | theme | positive (1.000) | positive (1.000) | food quality | (none) | I had the pizza special, which is 2 slices and a medium soda for 6 bucks. Overall, the pizza was pretty good. The crust is not you |
| R013 | theme | negative (0.999) | negative (0.999) | staff | food quality, staff | Hi, Every Year since I moved here to Pittsburgh since 2003 we went to the Getaway for St Patrick's Day. 3 years ago the food was t |
| R025 | theme | positive (0.992) | positive (0.992) | staff, wait time | staff | Only complaint was when we arrived we were basically told we had to wait for another party to arrive prior to being seated. Was to |
| R026 | theme | negative (0.999) | negative (0.999) | (none) | food quality | The sushi is great but the food on the bar is very average to below in my opinion. We very rarely come but sometimes brave the lit |
| R034 | sentiment | negative (0.924) | positive (0.791) | (none) | (none) | I went here last night slummin'. Uh huh, that's right, I said it. This is not the go to place for authentic Mexican food, by now m |
| R036 | theme | positive (0.990) | positive (0.990) | food quality | cleanliness | The word "saloon " is pretty misleading as they only had 2 beers on tap. I can't say we experienced any meanness from the staff li |
| R050 | sentiment | neutral (0.323) | negative (0.838) | price | price | So this isn't the best Mexican food in town by far, but it isn't the worst either. My sister works just down the street from here, |
| R054 | theme | negative (1.000) | negative (1.000) | food quality | (none) | I don't know what has happened to RL, but the food is not nearly as good as it used to be, with the exception of the cheddar bay b |
| R055 | theme | positive (0.998) | positive (0.993) | food quality, staff, wait time | food quality, staff | I came here for the first time Saturday to watch the atrocious pitt vs. UVA football game. We got there early enough to secure Sea |

### Differing Reviews on `data/demo_150.csv (150)` (6 sentiment diffs, 23 theme-only diffs)

| ID | Diff Type | Python Sentiment | Browser Sentiment | Python Themes | Browser Themes | Review Preview |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| D002 | theme | positive (1.000) | positive (1.000) | food quality | (none) | So yummy & so fast! House special chicken & orange chicken are my favorites. Plus they use all white chicken breasts. I love that  |
| D006 | sentiment | negative (0.920) | neutral (0.498) | delivery | delivery | Domino's Pizza years ago was the butt joke of the century; nobody liked Domino's. The drivers were being pulled over for speeding  |
| D008 | theme | negative (0.997) | negative (0.997) | delivery, wait time | delivery, food quality, wait time | I have ordered twice from this place- sandwich (Italian), pizza (specialty), and a few sides. Food always takes too long to arrive |
| D010 | theme | negative (0.999) | negative (0.999) | (none) | food quality | I had such good luck with Sugar's (across the street), I decided to press my luck. Did you ever watch that show? I felt like there |
| D015 | theme | positive (0.991) | positive (0.986) | (none) | food quality, price | China Chili is good, but it was better before the city tore down the old little pink shit-hole building and made them move. The ne |
| D023 | theme | positive (1.000) | positive (1.000) | food quality | food quality, price | The inside of Vincent's has the distinct smell of wall-to-wall carpets and fried food - not necessarily 'bad,' but certainly punge |
| D026 | theme | negative (0.998) | negative (0.998) | order accuracy, staff, wait time | staff, wait time | DISABLED PEOPLE, PLEASE BEWARE I've been a patron of Cajun Queen for over a decade but my experience tonight was humiliating. I tr |
| D027 | sentiment | positive (0.874) | neutral (0.293) | delivery, wait time | delivery, wait time | This review is based entirely on a stuffed Chicago-style pizza that we got to go. It was DELICIOUS. I can honestly say I can't wai |
| D031 | theme | positive (0.998) | positive (0.997) | food quality | staff | Don't let the seedy location fool ya, this place is the bomb, serving up some of the most authentic Mexican I've ever tasted. Your |
| D033 | theme | positive (1.000) | positive (1.000) | food quality | (none) | Great mexican food and great salsa! They have an excellent breakfast burrito and lots of lunch specials. I love going here but the |
| D039 | theme | positive (0.998) | positive (0.998) | delivery, staff, wait time | delivery, price, staff, wait time | Old school charm, delish sandwiches. Cafeteria style service with custom options and delivery. My fave? Turkey reuben with kraut a |
| D045 | theme | negative (0.994) | negative (0.996) | food quality, staff | staff | This place is very close to my work, and I've gone three times as part of a group. The first two times, service was slow but not u |
| D051 | theme | negative (0.994) | negative (0.994) | food quality | food quality, price | Oh, Ritters. I'd actually give this place a 3.5. The food is nothing special...just basic, greasy, diner food. The rating is not f |
| D057 | theme | positive (0.848) | positive (0.926) | food quality | (none) | Haiku for Average Meals Service Waits I initially wrote my bad Haiku on the Midtown IHOP. I'd noted how few words and sentences pe |
| D066 | theme | negative (0.913) | negative (0.927) | food quality, wait time | food quality | I'm not a huge beer drinker so this review is mostly based on their food. I did try a sample of the vanilla porter which was more  |
| D067 | theme | positive (0.998) | positive (0.998) | wait time | (none) | When traveling on business, there's very little time in between meetings to get a descent bite to eat unless you're with clients.  |
| D068 | sentiment+theme | negative (0.981) | neutral (0.300) | delivery, staff, wait time | delivery, staff | HOHO CHERRY HOUSE, not to be confused with a brothel, offers average food at cheap prices. Fast delivery and friendly staff. No ma |
| D069 | theme | negative (0.999) | negative (0.999) | (none) | food quality | Let's face it, this is not Japanese food. The food is ok but it is really more or less Chinese food. The soups taste Chinese and l |
| D080 | theme | positive (1.000) | positive (1.000) | price, wait time | price | I like the Matador. The food is not Gourmet, but everyone in our group enjoyed it. The prices are reasonable ($10-12 entree and si |
| D086 | theme | positive (0.992) | positive (0.997) | food quality | (none) | The food is unforgettable, but unfortunately so is the bill. Sicilian themed with fresh ingredients in an intimate setting all pre |
| D096 | sentiment | neutral (0.328) | positive (0.828) | price | price | This is an interesting mall for me. From the outside it looks nice. The grounds are well kept and everything seems to be in good r |
| D098 | theme | positive (1.000) | positive (1.000) | (none) | wait time | Perfect. Cocktails in the bar. Room service for breakfast. The suite was beautiful. Romantic. NYE already booked. Great location a |
| D114 | theme | positive (1.000) | positive (1.000) | food quality | (none) | Cheddar burger, check. Vanilla shake, check. Food coma, double check!!! This place is old school burgers, fries and shakes; and th |
| D116 | theme | negative (1.000) | negative (0.999) | (none) | wait time | Thought I would stop at drive thru for quick lunch, twenty minute later with two cars in front of me waiting on there order i deci |
| D123 | theme | negative (0.773) | negative (0.889) | food quality | cleanliness, food quality | I was very excited to try this place since the closure of Maharaja left us without a good Indian buffet on the side of Pittsburgh  |
| D137 | theme | negative (0.997) | negative (0.998) | staff | staff, wait time | This place was disappointing on different levels. First, the food was okay but not great. I thought the naan was below average and |
| D140 | sentiment+theme | positive (0.780) | neutral (0.418) | (none) | staff, wait time | Slow unfriendly service. Desert area of buffet was never stocked and was dirty. I ordered the wings and the wings were TINY. |
| D146 | theme | negative (0.999) | negative (0.999) | food quality | (none) | I have been to this place a few times and enjoyed the flavors. However I was VERY DISAPPOINTED for their lack of "respect" to what |
| D147 | sentiment | neutral (0.314) | positive (0.972) | food quality, staff | food quality, staff | Catering service review (my previous review was for their local cafes). I had to host a breakfast meeting for one of my project te |

---

## 4. Roman Urdu / Mixed-Language Browser Evaluation

| Dataset | Rows | Accuracy | Macro-F1 | Delta vs. English Accuracy |
| :--- | ---: | ---: | ---: | ---: |
| English (`data/to_label.csv`) | 60 | 0.800 | 0.573 | — |
| Roman Urdu (`data/roman_urdu_placeholder.csv`) | 25 | 0.520 | 0.284 | -0.280 (Macro-F1 -0.289) |

- **Browser runtime:** `4.11s` (`16.44s / 100 reviews`)
- **Python FP32 vs. Browser ONNX `q8` sentiment parity (Roman Urdu):** **25 / 25 (100.0%)**
- **Automatic non-English detector:** `88%` flagged non-English (UI warning triggered: **Yes**).

### Roman Urdu Per-Class Precision, Recall & F1 (Browser ONNX)

| Class | Support | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: |
| negative | 13 | 0.545 | 0.923 | 0.686 |
| neutral | 3 | 0.000 | 0.000 | 0.000 |
| positive | 9 | 0.333 | 0.111 | 0.167 |

### Roman Urdu Confusion Matrix (Rows = True, Columns = Predicted)

| True \ Predicted | negative | neutral | positive |
| :--- | ---: | ---: | ---: |
| **negative** | 12 | 0 | 1 |
| **neutral** | 2 | 0 | 1 |
| **positive** | 8 | 0 | 1 |

# Part A: data foundation and statistical audit


**Reproducibility:** Run `python data/generate_data.py`, then `python scripts/partA_clean_and_audit.py` from the repository root. All fitted statistics, exploratory results and hypothesis tests use **training orders only**. Test orders are reserved for later modeling evaluation; no test observations are used to fit fences or imputers. Random split seed: 42, stratified on `cancelled`.


## Cleaning and preprocessing log

| Stage | Row count | Missing cells (4 tracked columns) |
| --- | --- | --- |
| Raw input | 12400 | 1245 |
| Cleaning step 1: exact duplicates | 12000 | 1200 |
| Cleaning step 2: standardise strings / weather NA | 12000 | 1440 |
| Cleaning step 3: numeric / timestamp types | 12000 | 1440 |
| Cleaning step 4: impossible values | 11960 | 1437 |
| Outlier flags (train; no rows removed) | 9568 | 1148 |
| Outlier flags (test; no rows removed) | 2392 | 289 |
| Imputation (train) | 9568 | 0 |
| Imputation (test) | 2392 | 0 |


**Cleaned rows:** 11,960; split: 9,568 train and 2,392 test. The split occurs before all training statistics. Outliers are flagged but never removed, capped or modified.


**Train-only value fences:** Q1 - 1.5 x IQR = -589.000000; Q3 + 1.5 x IQR = 2059.000000. **Flags:** train = 124, test = 30.


**Train-only imputers:** numeric medians: {'distance_km': 3.56, 'prep_time_min': 18.2, 'rider_load': 2.0}; weather mode: `clear`. Missing cells after imputation: train = 0, test = 0. The un-imputed split files deliberately retain missingness for pipelines in Part B.


## Merge audit and pandas aggregates


Restaurant left_only: 0; customer left_only: 0. Both joins validated as many-to-one.


### City x weather: average delivery, order count, cancellation rate

| city | weather | mean_delivery_time_min | order_count | cancellation_rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.683033 | 1332 | 0.059309 |
| Bengaluru | rain | 57.987857 | 420 | 0.052381 |
| Bengaluru | heavy_rain | 65.616429 | 140 | 0.164286 |
| Mumbai | clear | 51.495473 | 1502 | 0.073236 |
| Mumbai | rain | 58.149884 | 431 | 0.074246 |
| Mumbai | heavy_rain | 64.611290 | 186 | 0.134409 |
| Delhi | clear | 51.387730 | 1304 | 0.052147 |
| Delhi | rain | 57.213203 | 409 | 0.046455 |
| Delhi | heavy_rain | 64.714094 | 149 | 0.134228 |
| Hyderabad | clear | 51.418014 | 1249 | 0.056845 |
| Hyderabad | rain | 56.650411 | 365 | 0.063014 |
| Hyderabad | heavy_rain | 65.838655 | 119 | 0.117647 |
| Pune | clear | 51.621429 | 1372 | 0.051020 |
| Pune | rain | 57.215187 | 428 | 0.056075 |
| Pune | heavy_rain | 67.693827 | 162 | 0.160494 |


### Percent of orders taking over 60 minutes by city

| city | pct_over_60 |
| --- | --- |
| Bengaluru | 30.285412 |
| Mumbai | 30.108542 |
| Delhi | 30.719656 |
| Hyderabad | 29.197923 |
| Pune | 30.020387 |


## NumPy validation


All arrays were extracted from the **same imputed training orders** used in the pandas merge. Broadcast Boolean masks and reductions on the row axis; no Python loops over rows.

| city | clear | rain | heavy_rain |
| --- | --- | --- | --- |
| Bengaluru | 51.683033 | 57.987857 | 65.616429 |
| Mumbai | 51.495473 | 58.149884 | 64.611290 |
| Delhi | 51.387730 | 57.213203 | 64.714094 |
| Hyderabad | 51.418014 | 56.650411 | 65.838655 |
| Pune | 51.621429 | 57.215187 | 67.693827 |


Max absolute differences: percent over 60 = **3.5527136788e-15**; mean time matrix = **1.06581410364e-13**. Both < 1e-6 (asserted).


## Training-only exploratory analysis


### Skewness before and after log1p

| Feature | Skewness original | Skewness log1p |
| --- | --- | --- |
| delivery_time_min | 0.717260 | -0.073006 |
| order_value_inr | 10.577801 | 0.674052 |


### Top three absolute Pearson correlations with delivery time

| Feature | Pearson r |
| --- | --- |
| distance_km | 0.782005 |
| prep_time_min | 0.370282 |
| rider_load | 0.191450 |


### Data-quality dimensions (unique affected rows in raw deduplicated orders)

| Dimension | Concrete defect | Affected rows | Cleaning / validation step |
| --- | --- | --- | --- |
| Accuracy | Zero items or negative distance (unique rows) | 40 | 4: remove impossible values |
| Completeness | Blank numeric cells or weather encoded as text NA (unique rows) | 1382 | 2: convert NA marker; remaining blanks imputed after split (no cleaning-step removal) |
| Consistency | Day-first date, INR text, or noncanonical city spelling/case (unique rows) | 4408 | 2: strings; 3: explicit date and currency parsing |
| Timeliness | Timestamps outside 2026-01-01 through 2026-04-30 or future relative to execution | 0 | 3: parse; task 3 asserts window (none found if 0) |


Additional raw evidence: exact duplicate rows = 400; initial missing cells = 1245; blank missing cells after deduplication = 1200; text `NA` weather markers after deduplication = 240; date strings in day-first format after deduplication = 2400; timestamps future relative to script execution = 0.


## Hypothesis testing (imputed training orders only)


### Shapiro-Wilk pretests (500 random observations per weather group)

| Weather | Sample size | Shapiro W | p-value | Decision (alpha = .05) |
| --- | --- | --- | --- | --- |
| clear | 500 | 0.965823 | 2.174667486e-09 | Reject normality |
| rain | 500 | 0.982344 | 9.231738737e-06 | Reject normality |


**Test selection:** Mann-Whitney U (at least one Shapiro sample rejects normality).

### 1. Clear versus rain delivery times

- **H0:** Clear and rainy orders have the same delivery-time distribution (or equal means if t-test used).
- **H1:** Clear and rainy orders differ in delivery-time distribution (or means if t-test used).
- **Statistic:** U = 89128.500000
- **p-value:** 3.99595614e-15
- **Significance level:** α = 0.05
- **Business decision:** Delivery-time distributions differ between clear and rainy weather.


### 2. City delivery times (Kruskal-Wallis)

- **H0:** Delivery-time distributions are the same in all five cities.
- **H1:** At least one city differs in delivery-time distribution.
- **Statistic:** H = 2.993592
- **p-value:** 0.558898407
- **Significance level:** α = 0.05
- **Business decision:** No city-level difference detected at 5% significance.


### 3. Payment mode versus cancellation (chi-square independence)


**Observed frequency table:**

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |


**Expected frequency table under H0:**

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1810.269022 | 126.730978 |
| cod | 1701.858487 | 119.141513 |
| upi | 4577.541388 | 320.458612 |
| wallet | 852.331104 | 59.668896 |

### Chi-square test

- **H0:** Payment mode and cancellation status are independent.
- **H1:** Payment mode and cancellation status are associated.
- **Statistic:** chi-square = 182.224912; df = 3
- **p-value:** 2.917232518e-39
- **Significance level:** α = 0.05
- **Business decision:** Cancellation rates are associated with payment method.



An observed association does **not** establish causation because other factors, such as order value, location and customer behavior, may influence both payment choice and cancellation.

### 4. Mean delivery-time 95% confidence interval


Sample mean = **53.916607** min; sample standard deviation = **14.557477** min; n = **9568**; standard-error formula: x-bar +/- 1.96 x s / sqrt(n). Margin = **0.291697** min; **95% CI = [53.624911, 54.208304] min**.


Interpretation: Over repeated random samples, approximately 95% of intervals computed by this procedure would include the true population mean delivery time; this does not assign a 95% probability to the fixed unknown mean.


**Type I error (test 1):** Conclude that weather groups differ when they actually do not. **Type II error (test 1):** Fail to detect a real delivery-time difference between weather groups.

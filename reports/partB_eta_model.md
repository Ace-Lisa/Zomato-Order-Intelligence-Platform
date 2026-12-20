# Part B, Stage 1: delivery-time ETA regression

## Business framing and protocol

**Target:** `delivery_time_min` (continuous regression). **Primary unit:** root mean squared error (RMSE), minutes. The operational objective is to display an estimate customers can trust; large errors matter more under squared loss. Constant baseline predicts **the mean of the full training target** for every test order. Baseline held-out RMSE **14.749624 minutes**. Required improvement **at least 30%** (RMSE ≤ 10.324737 min). Final chosen model: **Lasso**, chosen only by training cross-validation. Its held-out RMSE **4.912042 min**, MAE **3.540573 min**, R² **0.889084**; improvement **66.70%**, **PASS**.

All preprocessing is inside a saved pipeline. Split: existing Part A stratified seed-42 training/test; separate **ETA validation split** is `train_test_split(train, test_size=0.2, random_state=42)` and is reused for every `val_rmse`, RF OOB comparison and XGBoost early stopping. Regularization and KNN use shuffled fivefold CV seed 42; randomized search uses threefold CV seed 42. Final holdout was evaluated only after selecting a single estimator. Model weights, imputations, scales and one-hot categories come from the corresponding fit subsets, never the test. Restaurant **frequency counts are target-free**, frozen once from the entire Part A training set, and embedded via the pipeline's first `FunctionTransformer(build_features, kw_args={"freq_counts":freq_counts})`; unknown IDs get count 0.

## Feature engineering and leakage register

Restaurant metadata join: `restaurant_id` -> `restaurants.csv`; timestamp -> hour, peak (19-21), sinusoidal hour sine/cosine; restaurant training-order count; distance x rain indicator; distance bin (≤3, 3-7, >7 km, plus missing). Continuous variables median-imputed and scaled, categoricals mode-imputed and one-hot encoded. Linear regressors use `OneHotEncoder(drop="first", handle_unknown="ignore")`, trees keep every category. Rank with intercept on the ETA-fitting subtraining design: **32/32** (full rank). The reference category for each dummy is the lexicographically first observed category; these are {'city': 'Bengaluru', 'weather': 'clear', 'payment_mode': 'card', 'cuisine': 'Biryani', 'distance_band': 'long'}.

| Raw column excluded from ETA predictor | Why |
|---|---|
| `order_id` | Identifier, no stable causal predictive meaning; risks memorization. |
| `customer_id` | Identifier, unsuitable for serving/generalization; customer attributes intentionally not joined. |
| `restaurant_id` | Identifier removed after mapping to frozen count and safe restaurant metadata. |
| `order_ts` | Raw timestamp replaced by hour-based transformations. |
| `delivery_time_min` | Target leakage: the outcome to predict. |
| `cancelled` | Other post-order outcome, not reliably available at quote time. |
| `refund_issued` | Subsequent event, direct target leakage of cancellation. |
| `is_value_outlier` | Train-derived post-hoc audit flag not part of original orders; avoid serving dependence. |

**Operational timing assumption:** This is an **in-progress ETA refresh** after restaurant acceptance and rider assignment. `prep_time_min` (current estimated preparation time) and `rider_load` (dispatch load) are **kept**, assuming both are available at refresh time. They must be excluded or replaced with real-time forecasts for an initial checkout quote; Part E must collect them for refresh inference. `order_value_inr`, items, payment mode and promo usage are assumed available for that same post-checkout refresh. Restaurant catalog measurements are assumed persisted at inference time.

## Models and validation

### KNN: 5-fold training CV across every odd k from 3 to 31

|         k |   cv_rmse_mean |   cv_rmse_std |   val_rmse |
|----------:|---------------:|--------------:|-----------:|
|  3.000000 |       7.726492 |      0.182334 |   7.705857 |
|  5.000000 |       7.334542 |      0.202830 |   7.326788 |
|  7.000000 |       7.137197 |      0.259601 |   7.117869 |
|  9.000000 |       7.098697 |      0.256781 |   7.017438 |
| 11.000000 |       7.075284 |      0.234794 |   6.995842 |
| 13.000000 |       7.052030 |      0.236563 |   6.985962 |
| 15.000000 |       7.057075 |      0.241482 |   6.976627 |
| 17.000000 |       7.060707 |      0.241158 |   6.981495 |
| 19.000000 |       7.078196 |      0.242737 |   7.014956 |
| 21.000000 |       7.081385 |      0.242032 |   7.025550 |
| 23.000000 |       7.099077 |      0.240269 |   7.042604 |
| 25.000000 |       7.114640 |      0.245157 |   7.043863 |
| 27.000000 |       7.134230 |      0.237010 |   7.068306 |
| 29.000000 |       7.141460 |      0.232243 |   7.069692 |
| 31.000000 |       7.156916 |      0.241591 |   7.084012 |

### Largest three linear coefficients (standardized numeric units; categorical coefficients relative to indicated dropped category)

| feature                 |   coefficient_min_per_scaled_unit |
|:------------------------|----------------------------------:|
| cat__weather_heavy_rain |                         14.091400 |
| num__distance_km        |                         11.182443 |
| cat__weather_rain       |                          5.938564 |

Numeric coefficient means **minutes of ETA change for a one-training-standard-deviation increase**, holding other variables fixed; for a dummy it reflects minutes relative to the previously named omitted level, not an absolute effect. Coefficients are associations and should not be interpreted causally.

### Regularization: 8-point logarithmic penalty grid (fivefold CV per value)

| model      |       alpha |   cv_rmse |   val_rmse |
|:-----------|------------:|----------:|-----------:|
| Ridge      |    0.001000 |  4.781112 |   4.776623 |
| Ridge      |    0.007197 |  4.781112 |   4.776621 |
| Ridge      |    0.051795 |  4.781110 |   4.776606 |
| Ridge      |    0.372759 |  4.781097 |   4.776498 |
| Ridge      |    2.682696 |  4.781099 |   4.775815 |
| Ridge      |   19.306977 |  4.785152 |   4.774980 |
| Ridge      |  138.949549 |  4.890385 |   4.854408 |
| Ridge      | 1000.000000 |  5.452017 |   5.358744 |
| Lasso      |    0.001000 |  4.780790 |   4.775794 |
| Lasso      |    0.007197 |  4.779835 |   4.771957 |
| Lasso      |    0.051795 |  4.796563 |   4.773840 |
| Lasso      |    0.372759 |  5.272207 |   5.224556 |
| Lasso      |    2.682696 |  7.888045 |   7.935249 |
| Lasso      |   19.306977 | 14.555099 |  14.309301 |
| Lasso      |  138.949549 | 14.555099 |  14.309301 |
| Lasso      | 1000.000000 | 14.555099 |  14.309301 |
| ElasticNet |    0.001000 |  4.781016 |   4.775151 |
| ElasticNet |    0.007197 |  4.789520 |   4.775686 |
| ElasticNet |    0.051795 |  4.972153 |   4.923803 |
| ElasticNet |    0.372759 |  5.812475 |   5.708157 |
| ElasticNet |    2.682696 |  9.772902 |   9.620346 |
| ElasticNet |   19.306977 | 14.428686 |  14.185503 |
| ElasticNet |  138.949549 | 14.555099 |  14.309301 |
| ElasticNet | 1000.000000 | 14.555099 |  14.309301 |

Best values by training CV: Ridge alpha=0.3727593720314938, Lasso alpha=0.0071968567300115215, ElasticNet alpha=0.001. **Lasso exact zeros** (fit on the 80% ETA subtraining partition at its CV-selected alpha): **2**, namely `cat__city_Mumbai`, `cat__cuisine_Pizza`. A zero dummy means no difference from its baseline conditional on other features. The L1 constraint can move coefficients to exactly zero at the optimum; Ridge's smooth L2 shrinkage generally makes coefficients small, not exactly zero. Ridge was also tuned with an **exhaustive GridSearchCV** over all eight alphas; optimum matched individual CV.

### Random forest, XGBoost and independent model comparison

RF OOB R² **0.808263**, RF ETA validation R² **0.823090** (same fixed 80/20 split). XGBoost validation-only early stopping: **best iteration 172**, validation RMSE **4.909603 minutes**; early stopping is **never used in a cross-validated estimator**. All 20 RandomizedSearchCV forest sets have rows in `experiments/experiment_log.csv`. XGBoost is a challenger checked on validation, not a CV-based winner. Random-forest held-out test R² is deliberately omitted to honor the stricter single-final-test protocol.

**RF impurity importance (top five preprocessed features):**

| feature                 |   importance |
|:------------------------|-------------:|
| num__distance_km        |     0.670908 |
| num__prep_time_min      |     0.138315 |
| num__distance_rain      |     0.070263 |
| cat__distance_band_long |     0.057039 |
| cat__weather_clear      |     0.013451 |

**RF permutation importance (top five original raw columns, validation RMSE increase):**

| feature       |   rmse_increase |
|:--------------|----------------:|
| distance_km   |       10.368518 |
| prep_time_min |        2.886063 |
| weather       |        2.167190 |
| order_ts      |        0.305473 |
| rider_load    |        0.132717 |

Impurity importance attributes split improvements to individual encoded columns and can favor high-cardinality or continuous variables; permutation importance instead measures the validation-performance impact of disrupting a raw input (and can dilute importance for correlated features).

**Training CV model leaders:**

| criterion        |   CV RMSE |   val RMSE |
|:-----------------|----------:|-----------:|
| Lasso            |  4.779835 |   4.771957 |
| ElasticNet       |  4.781016 |   4.775151 |
| Ridge            |  4.781097 |   4.776498 |
| LinearRegression |  4.781112 |   4.776623 |
| RandomForest     |  6.099631 |   6.018021 |
| KNN              |  7.052030 |   6.985962 |
| KNN              |  7.057075 |   6.976627 |
| KNN              |  7.060707 |   6.981495 |
| KNN              |  7.075284 |   6.995842 |
| KNN              |  7.078196 |   7.014956 |
| KNN              |  7.081385 |   7.025550 |
| KNN              |  7.098697 |   7.017438 |

## Experiment tracking and final holdout

All **62** rows available in `experiments/experiment_log.csv`. The required training file's **SHA-256** is `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411` (same in every row). `val_rmse` always refers to an estimator fit on the fixed 80% ETA subtraining partition; the **FINAL** row uses the chosen configuration's value before full-training refit. Only `FINAL` contains non-null test metrics. One final evaluation was used for selection-independent model assessment; the constant baseline's test RMSE shown above is descriptive, not a selection criterion.

## Test residuals and slices (reporting only)

Actual minus predicted mean **-0.039711 min**, standard deviation **4.912908 min**. The typical absolute estimate error (MAE) is **3.54 minutes**; RMSE is **4.91 minutes** and emphasizes large misses.

**By city**

| city      |          n |   rmse_min |   residual_std_min |
|:----------|-----------:|-----------:|-------------------:|
| Bengaluru | 518.000000 |   4.685337 |           4.689774 |
| Delhi     | 450.000000 |   4.667979 |           4.670530 |
| Hyderabad | 426.000000 |   4.920564 |           4.926125 |
| Mumbai    | 525.000000 |   4.812715 |           4.817210 |
| Pune      | 473.000000 |   5.452707 |           5.445665 |

**By distance band** (3 km and 7 km cutpoints; missing distance excluded from numeric bands and measured separately)

| distance_segment    |           n |   rmse_min |   residual_std_min |
|:--------------------|------------:|-----------:|-------------------:|
| short (<=3 km)      |  950.000000 |   3.591445 |           3.593326 |
| medium (>3 to 7 km) | 1021.000000 |   4.192198 |           4.193349 |
| long (>7 km)        |  330.000000 |   5.576671 |           5.582117 |
| distance missing    |   91.000000 |  13.769951 |          13.831133 |

Error spread in the distance bands should inform wider displayed ETA windows for segments with higher residual SD, rather than displaying false precision. The **least reliable RMSE distance segment here is distance missing**. This model assumes observed preparation estimates and live rider loads are actually available when refreshed; its accuracy would degrade if used before those inputs exist. Weather and travel disruptions are only coarsely represented, so uncertainty can be understated in adverse conditions.

## Export and safety

Final pipeline saved at `models/eta_pipeline.joblib`, size **3,703 bytes** (0.004 MB, below 25 MB), **SHA-256 `697b6c4f3d2434d4c6883bd46bd348ffc101a761eda4ac473464ec82cb2cb4a0`**. Successfully reloaded and predicted five holdout rows. **Never load a joblib/pickle model from an untrusted source** because deserialization can execute arbitrary code.

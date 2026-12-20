# Part B Stage 2: cancellation risk classification

## Business framing / prevalence

Positive class = `cancelled == 1`. Train: negative **8942**, positive **626** (rate 0.065426); test: negative **2235**, positive **157** (rate 0.065635). A never-cancelled dummy has held-out accuracy **0.934365**; the no-skill precision-recall AUC benchmark is the positive test share, **0.065635**.

Accuracy hides missed cancellations because the vast majority finish successfully; even a model that never raises an alert looks successful on accuracy alone. ROC-AUC averages discrimination across false-positive rates without foregrounding positive-class precision, whereas PR-AUC directly summarizes the recall/precision trade-off when cancellation alerts are rare.

Business costs: false negative **INR 120** wasted dispatch; false positive **INR 15** confirmation call. Costs are reported in INR per 1,000 orders.

## Deliberate leakage demonstration and register

A *diagnostic-only* plain logistic model appended `refund_issued` and `delivery_time_min` to the standard preprocessed features and yielded test ROC-AUC **0.997925**. These are post-outcome information and must not be present in an order-time deployment. All subsequent approaches exclude them.

| Excluded raw/derived field | Reason |
|---|---|
| `cancelled` | Classification target. |
| `refund_issued` | Decision after cancellation; serious hindsight leakage. |
| `delivery_time_min` | Observed only after delivery, unavailable at order placement. |
| `order_id` | Unique transaction identifier, not a serving predictor. |
| `customer_id` | High-cardinality ID, not reliably generalizable; not encoded. |
| `restaurant_id` | Raw ID replaced by train-frozen restaurant frequency and restaurant attributes. |
| `order_ts` | Raw timestamp replaced by cyclical hour and peak indicators. |
| `is_value_outlier` | Retrospective audit flag, excluded from serving features. |

**Availability contract:** As in Stage 1, this estimator is for proactive intervention *after restaurant acceptance and rider assignment*, when a live `prep_time_min` estimate and `rider_load` can be known, so both are retained. For a strict pre-dispatch checkout estimate these are not known and must be removed and retrained; do not silently use future measurements. Other predictors represent order details available after checkout. Metadata comes from the local restaurant catalog, frequency counts were frozen from Part A training with no target labels.

## Logistic regression default threshold 0.5

Plain logistic default (max_iter increased for convergence but weight and penalty defaults retained):

|          TN |       FP |         FN |        TP |   precision |   recall |       F1 |   cost_INR_per_1000 |
|------------:|---------:|-----------:|----------:|------------:|---------:|---------:|--------------------:|
| 2228.000000 | 7.000000 | 143.000000 | 14.000000 |    0.666667 | 0.089172 | 0.157303 |         7217.809365 |

Class-weight-balanced logistic:

|          TN |         FP |        FN |         TP |   precision |   recall |       F1 |   cost_INR_per_1000 |
|------------:|-----------:|----------:|-----------:|------------:|---------:|---------:|--------------------:|
| 1659.000000 | 576.000000 | 41.000000 | 116.000000 |    0.167630 | 0.738854 | 0.273263 |         5668.896321 |

Confusion-matrix convention: TN, FP, FN, TP. Precision, recall and F1 were independently recomputed from these four cells **and asserted equal to sklearn** for each model.

Five test examples: hard labels versus probabilities:

|      order_id |   actual |   prob_default |   prediction_default |   prob_weighted |   prediction_weighted |
|--------------:|---------:|---------------:|---------------------:|----------------:|----------------------:|
| 100376.000000 | 0.000000 |       0.021573 |             0.000000 |        0.204716 |              0.000000 |
| 105045.000000 | 0.000000 |       0.223214 |             0.000000 |        0.800872 |              1.000000 |
| 105272.000000 | 0.000000 |       0.009787 |             0.000000 |        0.119180 |              0.000000 |
| 104708.000000 | 0.000000 |       0.007394 |             0.000000 |        0.092913 |              0.000000 |
| 101619.000000 | 1.000000 |       0.536559 |             1.000000 |        0.940372 |              1.000000 |

## Five-approach stratified fivefold comparison

Identical `StratifiedKFold(n_splits=5,shuffle=True,random_state=42)` splits are used for each pipeline. Fold-specific imputers and encoders fit only on that fold’s training subset. The SMOTE pipeline is `imblearn.pipeline.Pipeline([features,preprocess,SMOTE,model])`; resampling occurs during `fit` only, *after preprocessing*, and never modifies validation or test folds. Logistic one-hot uses `drop="first"`; forests and XGBoost use full dummy encoding.

| approach                |   precision |   recall |       F1 |   PR_AUC |   PR_AUC_fold_sd |   ROC_AUC |
|:------------------------|------------:|---------:|---------:|---------:|-----------------:|----------:|
| XGBoost weighted        |    0.169152 | 0.648597 | 0.268141 | 0.271075 |         0.035431 |  0.779296 |
| Logistic default        |    0.513389 | 0.052686 | 0.094963 | 0.259092 |         0.038078 |  0.778990 |
| Logistic SMOTE in fold  |    0.513389 | 0.052686 | 0.094963 | 0.259092 |         0.038078 |  0.778990 |
| Logistic class-weighted |    0.149343 | 0.675797 | 0.244544 | 0.247264 |         0.033461 |  0.776306 |
| RandomForest balanced   |    0.215135 | 0.418641 | 0.283860 | 0.240199 |         0.032198 |  0.773236 |

Model selected solely by largest training mean PR-AUC: **XGBoost weighted**, mean **0.271075**. Runner-up: **Logistic default**, mean **0.259092**; difference **0.011983**. This is a **near tie**, smaller than at least one of the two reported fold standard deviations; choice still follows the stated mean PR-AUC criterion.

## Interpretable tree and pruning

| model    |   train_PR_AUC |   test_PR_AUC |
|:---------|---------------:|--------------:|
| Unpruned |       1.000000 |      0.080212 |
| Pruned   |       0.213571 |      0.210186 |

Train-test PR-AUC gap: unpruned **0.919788**, pruned **0.003386**. Root Gini by hand `1 - p_positive^2 - p_negative^2` = **0.122291609574**; library = **0.122291609574**, assertion < 1e-9 passed.

Text rules, pruned tree (at most depth four):

```text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- num__order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- num__order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.27
|   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.27
|   |   |   |--- cat__cuisine_Pizza <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cat__cuisine_Pizza >  0.50
|   |   |   |   |--- class: 0

```

## Threshold optimization: OOF training only

For each threshold 0.05 through 0.95 inclusive, step 0.01: total cost = `(120*FN + 15*FP) / n * 1000`. To avoid test tuning, all 91 thresholds use fivefold out-of-fold training probabilities from the **selected model**, with each order scored by a fold in which it was absent from fitting.

Minimum OOF cost threshold **0.58**, OOF cost **5689.276756 INR/1,000**. Training sweep saved in `reports/cancel_threshold_sweep.csv`; chosen threshold saved in `models/cancel_threshold.json`.

Holdout evaluation (the threshold was frozen first):

|   threshold |          TN |         FP |        FN |         TP |   precision |   recall |       F1 |   cost_INR_per_1000 |
|------------:|------------:|-----------:|----------:|-----------:|------------:|---------:|---------:|--------------------:|
|    0.580000 | 1895.000000 | 340.000000 | 63.000000 |  94.000000 |    0.216590 | 0.598726 | 0.318105 |         5292.642140 |
|    0.500000 | 1742.000000 | 493.000000 | 49.000000 | 108.000000 |    0.179700 | 0.687898 | 0.284960 |         5549.749164 |

## SHAP TreeExplainer: XGBoost

Explanations are computed with the full-one-hot XGBoost tree from the training data, whether or not that was the highest-CV-PR-AUC selected model. Global top five by mean absolute SHAP are based on the first 400 held-out orders (reporting only):

| feature               |   mean_abs_SHAP_logodds |
|:----------------------|------------------------:|
| num__rider_load       |                0.458724 |
| cat__payment_mode_cod |                0.407495 |
| num__distance_km      |                0.403467 |
| num__order_value_inr  |                0.396886 |
| num__promo_used       |                0.207016 |

Local SHAP quantity is the **raw log-odds margin**, not the probability. For three held-out examples selected by XGBoost predicted risk (maximum, median, minimum), the assertion `abs(base+sum(shap)-xgboost.predict(...,output_margin=True)) < 1e-4` passed:

| order_risk_group   |   order_id |   risk_probability |   base_logodds | top_3_signed_SHAP_logodds                                                                         |   SHAP_sum_plus_base |   raw_model_margin |   absolute_error | operations_interpretation                                                                                                                             |
|:-------------------|-----------:|-------------------:|---------------:|:--------------------------------------------------------------------------------------------------|---------------------:|-------------------:|-----------------:|:------------------------------------------------------------------------------------------------------------------------------------------------------|
| highest risk       |     107570 |           0.951929 |       0.040615 | cat__weather_heavy_rain: +0.798465; num__distance_km: +0.795887; cat__payment_mode_cod: +0.520083 |             2.985818 |           2.985819 |         0.000001 | This order has higher cancellation log-odds than the model baseline, driven most by the listed signals; use the fixed cost-tuned threshold for calls. |
| median risk        |     108087 |           0.297444 |       0.040615 | num__distance_km: +1.103922; num__avg_prep_min: -0.705334; num__rider_load: -0.583692             |            -0.859498 |          -0.859498 |         0.000000 | This order has lower cancellation log-odds than the model baseline, driven most by the listed signals; use the fixed cost-tuned threshold for calls.  |
| lowest risk        |     100533 |           0.015619 |       0.040615 | num__order_value_inr: -1.264583; num__rider_load: -0.910217; num__rating: -0.766624               |            -4.143549 |          -4.143550 |         0.000001 | This order has lower cancellation log-odds than the model baseline, driven most by the listed signals; use the fixed cost-tuned threshold for calls.  |

## Saved artifacts, deployment notes

`models/cancel_pipeline.joblib` size **28,479 bytes**, SHA-256 **`09a910cdf7129208948ac48279011a826865e8099f4fd3b0140e6a0c65d8d6cb`**; build_features is its first pipeline step and `freq_counts` is inside it. Reload and five-row prediction equivalence asserted. **Never deserialize joblib/pickle from an untrusted source.**

## Sources consulted

- imbalanced-learn official Pipeline documentation: https://imbalanced-learn.org/stable/references/generated/imblearn.pipeline.Pipeline.html

- SHAP TreeExplainer reference: https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html

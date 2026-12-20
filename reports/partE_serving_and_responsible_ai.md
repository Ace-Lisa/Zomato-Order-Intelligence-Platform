# Part E: API serving, MLOps and responsible AI

## 1. API and exact train-to-serve contract

The FastAPI lifespan opens both fitted pipelines once and validates that each embeds `FunctionTransformer(build_features, kw_args={"freq_counts": frozen_train_counts})` as its first step. Supported `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk` and `POST /support/ask`. Pydantic rejects `items=0` or unsupported weather with HTTP 422. Five complete Part A holdout orders are compared pointwise to the models, tolerance 1e-9.

The ETA model is fitted Lasso (test RMSE **4.912042 min**) and cancellation is fitted weighted XGBoost (test PR-AUC **0.329925**), with cost threshold **0.55** from Stage 2 OOF experiments. Support is a deterministic, source-only local policy stub rather than a downloaded model; it provides input, similarity, and output guards. Its service fallback builds the same policy-ID-inclusive TF-IDF retrieval corpus, but does not claim to reproduce the hybrid BM25 ranking of Part D.

## 2. Packaging and container

Dockerfile uses Python 3.12 slim, copies dependency pins first, installs them and copies code later, then starts Uvicorn on 0.0.0.0:8000. No Torch runtime is imported by this API; it only serves the Stage 1 and Stage 2 scikit-learn/XGBoost pipelines plus the deterministic Part D support stub. The `.dockerignore` and `.gitignore` both exclude transient prediction logs, virtual environments and Chroma. Docker build was not executed here; commands and limitation appear in the verification log.

## 3. Shipment gates

The data gate checks the raw split schema, binary target, nonconstant predictors, minority rate ≥5%, and that fitted imputation yields finite transformed features with the expected transformed count. The model gate asserts ≥30% ETA RMSE reduction, cancellation PR-AUC ≥2× prevalence, and finite risk probabilities. The output gate asserts strictly positive ETA and 0/1 risk flags. Enforced as process exit code 0 only if all pass. The 5% share guard is configurable and deliberately relaxed relative to balance assumptions: legitimate rare cancellations must not be zeroed out by an overly aggressive majority-class requirement.

## 4. Logging and live metrics

Every prediction route writes one JSON object per line with timestamp, model version, endpoint, numeric result, confidence and own measured latency in milliseconds, retaining **no raw payloads, customer IDs, keys or personal data**. Total predictions/errors, a rolling last-100 risk-flag fraction and latency percentiles are in `mlops/monitoring.py`. The test-client exercise dispatches 200 simulated prediction requests, with actual P50/P95/P99 and sample JSONL lines in the verification log. P99 is operationally critical because it captures the slowest one percent of responses that may cause checkout or dispatcher timeouts even when the average looks acceptable.

## 5. Input drift audit

Every numeric input is included, even if a future deployment removes it from the predictive model. Dropped duplicate training-quantile edges are reported as actual bin counts, with the binary `promo_used` occupying one bin (PSI zero by definition). KS test ignores missing values; four categories of weather (including missing) are included in categorical PSI. PSI adds 1e-4 to empty shares before applying Σ (current − reference) log(current/reference).

### Existing 20% Part A test set versus training reference

| feature         |   bins |       KS_D |       KS_p |      PSI | drift    | model_feature   |
|:----------------|-------:|-----------:|-----------:|---------:|:---------|:----------------|
| items           |      6 |   0.008048 |   0.999620 | 0.000744 | no drift | yes             |
| order_value_inr |     10 |   0.013273 |   0.886114 | 0.001676 | no drift | yes             |
| distance_km     |     10 |   0.014177 |   0.847073 | 0.003085 | no drift | yes             |
| prep_time_min   |     10 |   0.014361 |   0.832381 | 0.002971 | no drift | yes             |
| rider_load      |      5 |   0.004769 |   1.000000 | 0.000899 | no drift | yes             |
| promo_used      |      1 |   0.008048 |   0.999620 | 0.000000 | no drift | yes             |
| weather         |      4 | nan        | nan        | 0.000682 | no drift | yes             |

### Deliberately shifted test: distance plus 4km and heavy rain exactly 25%

| feature         |   bins |       KS_D |       KS_p |      PSI | drift             | model_feature   |
|:----------------|-------:|-----------:|-----------:|---------:|:------------------|:----------------|
| items           |      6 |   0.008048 |   0.999620 | 0.000744 | no drift          | yes             |
| order_value_inr |     10 |   0.013273 |   0.886114 | 0.001676 | no drift          | yes             |
| distance_km     |     10 |   0.617845 |   0.000000 | 4.894525 | significant drift | yes             |
| prep_time_min   |     10 |   0.014361 |   0.832381 | 0.002971 | no drift          | yes             |
| rider_load      |      5 |   0.004769 |   1.000000 | 0.000899 | no drift          | yes             |
| promo_used      |      1 |   0.008048 |   0.999620 | 0.000000 | no drift          | yes             |
| weather         |      4 | nan        | nan        | 0.232559 | significant drift | yes             |

The shifted set contains exactly **598/2392 heavy-rain orders** after relabeling other weather values including missing, chosen with seed 42. Initial heavy-rain count was **184**, so **414** records were relabeled. Use PSI <0.1 as no drift, 0.1–0.2 as monitor and >0.2 as significant drift; KS p-value is presented independently.

### Retraining rule

If significant PSI (>0.2) persists in two successive weekly windows or holdout performance breaches release-gate minima, alert the data owner and initiate a reviewed retraining request with delayed outcome labels. Do not promote until fresh cross-validation, fairness tests, calibration and a new untouched holdout pass.

## 6. Responsible AI: fairness and human oversight

### Per-city cancellation outcomes at the fixed 0.55 threshold

| city      |   n |   positive_orders |   selection_rate |      TPR |      FPR |   precision |
|:----------|----:|------------------:|-----------------:|---------:|---------:|------------:|
| Bengaluru | 518 |                33 |         0.200772 | 0.575758 | 0.175258 |    0.182692 |
| Delhi     | 450 |                25 |         0.188889 | 0.640000 | 0.162353 |    0.188235 |
| Hyderabad | 426 |                29 |         0.197183 | 0.689655 | 0.161209 |    0.238095 |
| Mumbai    | 525 |                29 |         0.240000 | 0.689655 | 0.213710 |    0.158730 |
| Pune      | 473 |                41 |         0.196617 | 0.609756 | 0.157407 |    0.268817 |

Demographic parity difference = max(selection_rate) − min(selection_rate) **0.051111**; equal opportunity difference = max(TPR) − min(TPR) **0.113898**; selection ratio = min(selection_rate)/max(selection_rate) **0.787037**; below 0.80 is **FLAGGED**.

There are only roughly 25–41 ground-truth cancelled orders in each city, so TPR gaps are noisy and cannot establish discrimination or causation. Mitigation: audit false-positive contacts by location, then consider calibrated, constrained thresholds after independent validation; trade-off: improving equal opportunity may increase unnecessary calls and dispatch costs.

### Human review bands (thresholds anchored to 0.55 cost-optimal call cutoff)

| risk_band     | action               |   test_orders |   orders_per_1000 | cost_implication                                                              |
|:--------------|:---------------------|--------------:|------------------:|:------------------------------------------------------------------------------|
| <0.20         | no action            |           749 |        313.127090 | No incremental contact cost; missed cancellations may cost INR 120 each.      |
| 0.20 to <0.55 | confirmation message |          1151 |        481.187291 | Assume INR 15 per unnecessary contact as conservative upper bound.            |
| >=0.55        | human support call   |           492 |        205.685619 | INR 15 per unnecessary human call; aims to avoid INR 120 missed cancellation. |

Below 0.20 no proactive action; between 0.20 and 0.55 offer a low-friction confirmation message; at or above 0.55 route to a human operator, not auto-block. The intermediate 0.20 cut-off is an operational triage proposal, **not separately optimized by the Stage 2 cost sweep**, and its contacts are not included in the Stage 2 fixed-threshold cost estimate.

### Privacy threats, pseudonymisation and anonymisation

**Pseudonymisation** replaces an identifier with a reversible or separately linkable token while retaining a way to reconnect records. **Anonymisation** irreversibly removes practical links to an identifiable individual under the relevant threat model. Prediction logs should store no identifiers at all, rather than pseudonymized IDs, because the inference audit only requires aggregate latency/outcome monitoring.

### Full column/key inventory for original generated data and split files

| file              | column_or_key       | classification    | decision                                                                |
|:------------------|:--------------------|:------------------|:------------------------------------------------------------------------|
| orders.csv        | order_id            | quasi-identifier  | minimize aggregation and access                                         |
| orders.csv        | customer_id         | direct identifier | do not log; retain only for secured offline joins                       |
| orders.csv        | restaurant_id       | quasi-identifier  | minimize aggregation and access                                         |
| orders.csv        | order_ts            | quasi-identifier  | minimize aggregation and access                                         |
| orders.csv        | city                | quasi-identifier  | minimize aggregation and access                                         |
| orders.csv        | items               | non-identifying   | only model-required values, aggregated                                  |
| orders.csv        | order_value_inr     | non-identifying   | only model-required values, aggregated                                  |
| orders.csv        | distance_km         | non-identifying   | only model-required values, aggregated                                  |
| orders.csv        | prep_time_min       | non-identifying   | only model-required values, aggregated                                  |
| orders.csv        | rider_load          | non-identifying   | only model-required values, aggregated                                  |
| orders.csv        | weather             | non-identifying   | only model-required values, aggregated                                  |
| orders.csv        | payment_mode        | non-identifying   | only model-required values, aggregated                                  |
| orders.csv        | promo_used          | non-identifying   | only model-required values, aggregated                                  |
| orders.csv        | delivery_time_min   | non-identifying   | only model-required values, aggregated                                  |
| orders.csv        | cancelled           | non-identifying   | only model-required values, aggregated                                  |
| orders.csv        | refund_issued       | non-identifying   | only model-required values, aggregated                                  |
| restaurants.csv   | restaurant_id       | quasi-identifier  | minimize aggregation and access                                         |
| restaurants.csv   | cuisine             | non-identifying   | only model-required values, aggregated                                  |
| restaurants.csv   | rating              | non-identifying   | only model-required values, aggregated                                  |
| restaurants.csv   | avg_prep_min        | non-identifying   | only model-required values, aggregated                                  |
| restaurants.csv   | price_tier          | non-identifying   | only model-required values, aggregated                                  |
| customers.csv     | customer_id         | direct identifier | do not log; retain only for secured offline joins                       |
| customers.csv     | city                | quasi-identifier  | minimize aggregation and access                                         |
| customers.csv     | monthly_orders      | quasi-identifier  | minimize aggregation and access                                         |
| customers.csv     | avg_order_value_inr | non-identifying   | only model-required values, aggregated                                  |
| customers.csv     | promo_share         | non-identifying   | only model-required values, aggregated                                  |
| customers.csv     | late_night_share    | quasi-identifier  | minimize aggregation and access                                         |
| anomaly_truth.csv | order_id            | quasi-identifier  | minimize aggregation and access                                         |
| interactions.csv  | user_id             | direct identifier | do not log; retain only for secured offline joins                       |
| interactions.csv  | restaurant_id       | quasi-identifier  | minimize aggregation and access                                         |
| interactions.csv  | rating              | non-identifying   | only model-required values, aggregated                                  |
| tickets.csv       | ticket_id           | direct identifier | do not log; retain only for secured offline joins                       |
| tickets.csv       | text                | quasi-identifier  | minimize aggregation and access                                         |
| tickets.csv       | category            | non-identifying   | only model-required values, aggregated                                  |
| train.csv         | order_id            | quasi-identifier  | minimize aggregation and access                                         |
| train.csv         | customer_id         | direct identifier | do not log; retain only for secured offline joins                       |
| train.csv         | restaurant_id       | quasi-identifier  | minimize aggregation and access                                         |
| train.csv         | order_ts            | quasi-identifier  | minimize aggregation and access                                         |
| train.csv         | city                | quasi-identifier  | minimize aggregation and access                                         |
| train.csv         | items               | non-identifying   | only model-required values, aggregated                                  |
| train.csv         | order_value_inr     | non-identifying   | only model-required values, aggregated                                  |
| train.csv         | distance_km         | non-identifying   | only model-required values, aggregated                                  |
| train.csv         | prep_time_min       | non-identifying   | only model-required values, aggregated                                  |
| train.csv         | rider_load          | non-identifying   | only model-required values, aggregated                                  |
| train.csv         | weather             | non-identifying   | only model-required values, aggregated                                  |
| train.csv         | payment_mode        | non-identifying   | only model-required values, aggregated                                  |
| train.csv         | promo_used          | non-identifying   | only model-required values, aggregated                                  |
| train.csv         | delivery_time_min   | non-identifying   | only model-required values, aggregated                                  |
| train.csv         | cancelled           | non-identifying   | only model-required values, aggregated                                  |
| train.csv         | refund_issued       | non-identifying   | only model-required values, aggregated                                  |
| train.csv         | is_value_outlier    | non-identifying   | only model-required values, aggregated                                  |
| test.csv          | order_id            | quasi-identifier  | minimize aggregation and access                                         |
| test.csv          | customer_id         | direct identifier | do not log; retain only for secured offline joins                       |
| test.csv          | restaurant_id       | quasi-identifier  | minimize aggregation and access                                         |
| test.csv          | order_ts            | quasi-identifier  | minimize aggregation and access                                         |
| test.csv          | city                | quasi-identifier  | minimize aggregation and access                                         |
| test.csv          | items               | non-identifying   | only model-required values, aggregated                                  |
| test.csv          | order_value_inr     | non-identifying   | only model-required values, aggregated                                  |
| test.csv          | distance_km         | non-identifying   | only model-required values, aggregated                                  |
| test.csv          | prep_time_min       | non-identifying   | only model-required values, aggregated                                  |
| test.csv          | rider_load          | non-identifying   | only model-required values, aggregated                                  |
| test.csv          | weather             | non-identifying   | only model-required values, aggregated                                  |
| test.csv          | payment_mode        | non-identifying   | only model-required values, aggregated                                  |
| test.csv          | promo_used          | non-identifying   | only model-required values, aggregated                                  |
| test.csv          | delivery_time_min   | non-identifying   | only model-required values, aggregated                                  |
| test.csv          | cancelled           | non-identifying   | only model-required values, aggregated                                  |
| test.csv          | refund_issued       | non-identifying   | only model-required values, aggregated                                  |
| test.csv          | is_value_outlier    | non-identifying   | only model-required values, aggregated                                  |
| help_center.json  | doc_id              | quasi-identifier  | retain policy identifier/prompt only for evaluation; no request logging |
| help_center.json  | text                | quasi-identifier  | retain policy identifier/prompt only for evaluation; no request logging |
| golden_set.json   | question            | quasi-identifier  | retain policy identifier/prompt only for evaluation; no request logging |
| golden_set.json   | expected_doc_id     | quasi-identifier  | retain policy identifier/prompt only for evaluation; no request logging |

## 7. Model cards, ADRs and honest version-control provenance

Two model cards live under `docs/model_card_eta.md` and `docs/model_card_cancel_risk.md`, with overall and city/distance metrics, training data, known limitations, intended use and safety considerations. At least three decision records and a risk register are in `docs/decisions.md`. **Historical Git requirement remains unmet:** past-dated commits on eight earlier December dates were not fabricated. The current repository contains authentic commits made in the available task session, and the README explains how to preserve real incremental work on `main`.

## Source methodology notes

- FastAPI lifespan and TestClient context: https://fastapi.tiangolo.com/advanced/testing-lifespan/

- SciPy two-sample KS: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html

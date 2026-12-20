# Cancellation model card: weighted XGBoost v1

## Intended use
Operations triage after restaurant acceptance/rider assignment. A risk flag is an offer of human assistance, not an automatic cancellation, rejection or penalty.

## Training data
Synthetic Part A stratified seed-42 split, 9,568 train and 2,392 held out. Excludes refund_issued and delivery_time_min. Production assumes prep_time_min and rider_load available.

## Test metrics
PR-AUC 0.329925; cancelled prevalence 0.065635; threshold 0.55 chose from training out-of-fold cost sweep. Cost: false negative INR 120, false positive INR 15.

## City selection and outcomes at 0.55
| city      |   n |   positive_orders |   selection_rate |      TPR |      FPR |   precision |
|:----------|----:|------------------:|-----------------:|---------:|---------:|------------:|
| Bengaluru | 518 |                33 |         0.200772 | 0.575758 | 0.175258 |    0.182692 |
| Delhi     | 450 |                25 |         0.188889 | 0.640000 | 0.162353 |    0.188235 |
| Hyderabad | 426 |                29 |         0.197183 | 0.689655 | 0.161209 |    0.238095 |
| Mumbai    | 525 |                29 |         0.240000 | 0.689655 | 0.213710 |    0.158730 |
| Pune      | 473 |                41 |         0.196617 | 0.609756 | 0.157407 |    0.268817 |

## Limitations / ethical considerations
Rare cancellations make per-city TPR unstable. Synthetic data and class weighting require calibration checks before deployment. Do not equate payment method correlation with causation; keep final action reviewable and appealable.

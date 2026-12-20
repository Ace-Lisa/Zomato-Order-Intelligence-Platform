# Cancellation model card: weighted XGBoost v1

## Intended use
Operations triage after restaurant acceptance/rider assignment. A risk flag is an offer of human assistance, not an automatic cancellation, rejection or penalty.

## Training data
Synthetic Part A stratified seed-42 split, 9,568 train and 2,392 held out. Excludes refund_issued and delivery_time_min. Production assumes prep_time_min and rider_load available.

## Test metrics
PR-AUC 0.346430; cancelled prevalence 0.065635; threshold 0.55 chose from training out-of-fold cost sweep. Cost: false negative INR 120, false positive INR 15.

## City selection and outcomes at 0.55
| city      |   n |   positive_orders |   selection_rate |      TPR |      FPR |   precision |
|:----------|----:|------------------:|-----------------:|---------:|---------:|------------:|
| Bengaluru | 518 |                33 |         0.198842 | 0.575758 | 0.173196 |    0.184466 |
| Delhi     | 450 |                25 |         0.177778 | 0.640000 | 0.150588 |    0.200000 |
| Hyderabad | 426 |                29 |         0.199531 | 0.620690 | 0.168766 |    0.211765 |
| Mumbai    | 525 |                29 |         0.234286 | 0.689655 | 0.207661 |    0.162602 |
| Pune      | 473 |                41 |         0.192389 | 0.560976 | 0.157407 |    0.252747 |

## Limitations / ethical considerations
Rare cancellations make per-city TPR unstable. Synthetic data and class weighting require calibration checks before deployment. Do not equate payment method correlation with causation; keep final action reviewable and appealable.

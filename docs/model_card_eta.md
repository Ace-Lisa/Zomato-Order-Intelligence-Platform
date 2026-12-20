# ETA model card: Lasso regression v1

## Intended use
In-progress ETA refresh for Indian food-delivery operations only; not a guaranteed promise or initial checkout estimate because prep time and rider load must be available.

## Training data
Deterministic synthetic Part A cleaned orders: 9,568 train and 2,392 held out. All transformations embedded in the model; raw input order timestamps transformed into cyclical time.

## Overall test metrics
Baseline RMSE 14.749624 min, RMSE 4.912042 min, MAE 3.540573 min, R² 0.889084.

## City RMSE
| city      |   RMSE_min |
|:----------|-----------:|
| Bengaluru |   4.685337 |
| Delhi     |   4.667979 |
| Hyderabad |   4.920564 |
| Mumbai    |   4.812715 |
| Pune      |   5.452707 |

## Distance RMSE, retaining a separate missing category
| distance_band   |   RMSE_min |
|:----------------|-----------:|
| long (>7)       |   5.576671 |
| medium (3-7)    |   4.192198 |
| missing         |  13.769951 |
| short (<=3)     |   3.591445 |

## Limitations / ethical considerations
Synthetic patterns lack real disruptions, shift, geographic diversity and uncertainty bands. Large/missing-distance errors should be shown with careful uncertainty communication. Avoid logging raw customer identifiers; monitor location slices without treating protected attributes as causes.

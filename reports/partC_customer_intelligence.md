# Part C: customer segmentation, anomaly detection, restaurant recommendation

## 1. K-Means segmentation: K = 2 through 7

Customers: 1,800; all four behavioral features standardized using StandardScaler before K-Means. Every candidate uses `KMeans(n_clusters=K, n_init=10, random_state=42)`. WCSS is `inertia_`. Dunn index is computed **exactly from all customer pairs**, using Euclidean distances on standardized features: `min(distance between points assigned to different clusters) / max(distance between different points assigned to the same cluster)`. No centroids or samples substitute for either extremum.

|        K |        WCSS |   Dunn_index |   min_intercluster_point_distance |   max_intracluster_point_distance |
|---------:|------------:|-------------:|----------------------------------:|----------------------------------:|
| 2.000000 | 3587.042519 |     0.174048 |                          1.027620 |                          5.904245 |
| 3.000000 |  900.642647 |     0.334182 |                          1.027620 |                          3.075028 |
| 4.000000 |  811.790502 |     0.010842 |                          0.033340 |                          3.075028 |
| 5.000000 |  741.751326 |     0.013770 |                          0.033340 |                          2.421254 |
| 6.000000 |  702.148664 |     0.028165 |                          0.068196 |                          2.421254 |
| 7.000000 |  667.213076 |     0.028165 |                          0.068196 |                          2.421254 |

**Chosen K = 3**: WCSS falls sharply through three groups, with smaller proportional improvements beyond the three-segment elbow. The exact-point Dunn index at K=3 is 0.334182; compare its value against each alternative in the table. Dunn can behave nonmonotonically because one outlying point dominates its maximum within-cluster distance, so take both measures rather than blindly choosing the largest Dunn.

## 2. Unscaled segment profiles and PCA

|   segment |   size |   monthly_orders_mean |   avg_order_value_inr_mean |   promo_share_mean |   late_night_share_mean | business_segment          | recommended_action                                                               |
|----------:|-------:|----------------------:|---------------------------:|-------------------:|------------------------:|:--------------------------|:---------------------------------------------------------------------------------|
|         0 |    338 |              5.075976 |                 647.267929 |           0.150118 |                0.401598 | Premium late-night buyers | Improve late-night rider capacity for high-value basket orders.                  |
|         1 |    842 |              3.063040 |                 280.618480 |           0.100843 |                0.054454 | Routine budget diners     | Send a low-cost lunchtime reorder reminder after a completed delivery.           |
|         2 |    620 |              9.007887 |                 421.313806 |           0.450790 |                0.097419 | Loyal deal seekers        | Offer a loyalty-points promotion tied to order frequency, not blanket discounts. |

### PCA: explained variance of all four components

| component   |   variance_ratio |   cumulative_variance |
|:------------|-----------------:|----------------------:|
| PC1         |         0.534105 |              0.534105 |
| PC2         |         0.404573 |              0.938679 |
| PC3         |         0.033699 |              0.972378 |
| PC4         |         0.027622 |              1.000000 |

The ratios sum to 1.000000000000; **3 components** reach or exceed 95% of variation.

### Two-dimensional PCA centroid positions (centroids transformed in the fitted standardized PCA basis)

|   segment |       PC1 |       PC2 |
|----------:|----------:|----------:|
|  0.000000 |  1.433960 |  2.230463 |
|  1.000000 | -1.510578 |  0.039807 |
|  2.000000 |  1.269723 | -1.270023 |

PCA summarizes only linear variance and can overlook nonlinear shopping patterns. The first two axes can also discard behaviorally important information, especially when diverse spending and late-night habits share similar projections.

## 3. Basket anomalies on cleaned orders

On **11960** clean orders, including the original Part A training+test split, the ground-truth anomaly IDs present number **120**. The five Isolation Forest inputs are `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`; missing numeric values are filled by medians on this combined dataset (per Part C instruction). All anomalies remain in the dataset; anomaly labels are consulted **only for scoring**.

| method                               |   flagged_count |   true_positives |   precision |   recall |       F1 |
|:-------------------------------------|----------------:|-----------------:|------------:|---------:|---------:|
| z-score: absolute z > 3              |             120 |              120 |    1.000000 | 1.000000 | 1.000000 |
| IQR: outside Q1/Q3 +/- 1.5 IQR       |             156 |              120 |    0.769231 | 1.000000 | 0.869565 |
| IsolationForest (contamination 0.01) |             120 |              117 |    0.975000 | 0.975000 | 0.975000 |

Z-score uses population standard deviation (ddof=0) and absolute z>3. IQR fences are Q1=405.000, Q3=1064.000, lower=-583.500, upper=2052.500. Isolation Forest uses seed=42, contamination 0.01.

## 4. Isolation Forest threshold sensitivity and deployment recommendation

|   contamination |   flagged_count |   true_positives |   precision |   recall |       F1 |
|----------------:|----------------:|-----------------:|------------:|---------:|---------:|
|        0.005000 |       60.000000 |        60.000000 |    1.000000 | 0.500000 | 0.666667 |
|        0.010000 |      120.000000 |       117.000000 |    0.975000 | 0.975000 | 0.975000 |
|        0.020000 |      240.000000 |       120.000000 |    0.500000 | 1.000000 | 0.666667 |

Observed raw cleaned `order_value_inr` skewness: **10.456630** (compare Part A training-only skewness; this combined dataset is used only for Part C).

Deploy **z-score: absolute z > 3** as an initial anomaly alert because its observed F1 is the highest of the three methods. The basket-value series is strongly right-skewed (skewness 10.457), which can make z-scores fail: many extreme observations inflate the mean and standard deviation and mask moderately unusual orders. That vulnerability is theoretically present from the shape here, but **no masking failure is observed for the 120 labeled extreme baskets**: z-score recall and F1 are 1.000 and 1.000. All flagged orders need human or policy review; extreme baskets may still be legitimate.

## 5. Item-item collaborative restaurant recommender

`interactions.csv` has **19694 observed ratings**, **2996 users**, **80 restaurants**; matrix sparsity = `1 - #ratings / (#users * #restaurants)` = **91.783211%**. 20% held-out at random, `seed=42` => training ratings **15755**, test ratings **3939**.

For each training user, compute their mean over **their training ratings only** and subtract it from their observed ratings. Missing entries are literal zero in the mean-centered user-item matrix. Similarity = cosine between those centered restaurant columns. To predict `(u,i)`, retain restaurants rated by user u **with positive cosine similarity** to i, take the ten with greatest similarity (equal scores sorted by ascending restaurant ID), and compute user mean + `sum(sim*centered_rating)/sum(abs(sim))`. If no positive neighbor exists, default to the user mean; if the user has zero training history, default to the global **training** mean. Neither test ratings nor their associated user means influence model fitting or similarity estimation.

| predictor                       |   heldout_RMSE |
|:--------------------------------|---------------:|
| Global training mean            |       1.175105 |
| Item-based mean-centered cosine |       1.005450 |

The **item-based** method is lower by 0.169655 RMSE points. With 91.78% missing user-item cells, item neighborhoods provide localized information when shared rated items exist, but sparse neighbor coverage means many fallbacks still predict the user mean.

### Refit on ALL interaction data, then top five unrated restaurants per user

After the held-out RMSE comparison, user means and similarities were refitted using **all ratings**. Recommended restaurant IDs are filtered against ratings from **the entire interactions.csv**. Sort by rounded predicted rating to six decimals (descending), then by restaurant ID (ascending).

|   user_id |     rank |   restaurant_id |   predicted_rating |   rounded_rating_for_ordering |
|----------:|---------:|----------------:|-------------------:|------------------------------:|
|  1.000000 | 1.000000 |       71.000000 |           2.469076 |                      2.469076 |
|  1.000000 | 2.000000 |       58.000000 |           2.343936 |                      2.343936 |
|  1.000000 | 3.000000 |       56.000000 |           2.288605 |                      2.288605 |
|  1.000000 | 4.000000 |       46.000000 |           2.282392 |                      2.282392 |
|  1.000000 | 5.000000 |        6.000000 |           2.278685 |                      2.278685 |
|  2.000000 | 1.000000 |       42.000000 |           4.781524 |                      4.781524 |
|  2.000000 | 2.000000 |       68.000000 |           4.723649 |                      4.723649 |
|  2.000000 | 3.000000 |       10.000000 |           4.698831 |                      4.698831 |
|  2.000000 | 4.000000 |        8.000000 |           4.680101 |                      4.680101 |
|  2.000000 | 5.000000 |       59.000000 |           4.644614 |                      4.644614 |
|  3.000000 | 1.000000 |        1.000000 |           4.000000 |                      4.000000 |
|  3.000000 | 2.000000 |       11.000000 |           4.000000 |                      4.000000 |
|  3.000000 | 3.000000 |       12.000000 |           4.000000 |                      4.000000 |
|  3.000000 | 4.000000 |       13.000000 |           4.000000 |                      4.000000 |
|  3.000000 | 5.000000 |       14.000000 |           4.000000 |                      4.000000 |

## Run instructions and provenance

Run `python data/generate_data.py`, `python scripts/rebuild_partA_split.py`, then `python scripts/partC_customer_intelligence.py` from the repository root. The generator is deterministic (seed 2026); K-Means/Isolation Forest and split are explicitly seeded as documented. No item similarity or user mean learned from held-out ratings is used to compute the reported RMSE figures.

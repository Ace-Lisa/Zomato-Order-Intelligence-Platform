# Order Intelligence Capstone: Part A

Reproducible generated-data foundation, cleaning, stratified holdout, EDA and statistical audit. The generated dataset is **synthetic**, not observed platform data. Large baskets and transaction values are deliberately retained for Part C. `refund_issued` is deliberately leaky and must not be used as a pre-cancellation predictor in Part B.

## Setup and run

From the repository root, install dependencies using `python -m pip install -r requirements.txt`, then run:

```bash
python data/generate_data.py
python scripts/partA_clean_and_audit.py
```


## Data dictionary: `data/orders.csv`

| Column | Meaning | Source units / values |
| --- | --- | --- |
| `order_id` | Unique order identifier before injected duplicates | Integer |
| `customer_id` | Customer foreign key | Integer; joins with `customers.csv` |
| `restaurant_id` | Restaurant foreign key | Integer; joins with `restaurants.csv` |
| `order_ts` | Timestamp when order was placed | Text; ISO year-first or day-first `DD/MM/YYYY HH:MM` |
| `city` | Customer city of order | Bengaluru, Mumbai, Delhi, Hyderabad or Pune, with dirty spelling/case/space variants |
| `items` | Number of items purchased | Integer; deliberate zeros and very large anomaly baskets |
| `order_value_inr` | Total value of basket | INR; numeric text or `INR 1,240`-style text |
| `distance_km` | Delivery distance | Kilometres; missing values and negative errors |
| `prep_time_min` | Preparation time | Minutes; some missing |
| `rider_load` | Number of concurrent rider assignments | Count; some missing |
| `weather` | Weather during delivery | `clear`, `rain`, `heavy_rain`, `NA` marker |
| `payment_mode` | Customer payment method | `upi`, `card`, `cod`, `wallet` |
| `promo_used` | Promotional discount applied | 1=yes, 0=no |
| `delivery_time_min` | Delivery duration outcome | Minutes, continuous |
| `cancelled` | Order cancellation outcome | 1=yes, 0=no |
| `refund_issued` | Subsequent refund outcome | 1=yes, 0=no; **target leakage** for cancellation prediction |

## Other repository files

- `data/generate_data.py`: Deterministic original generator, seeded 2026.
- `data/restaurants.csv`: Restaurant attributes such as cuisine, rating, typical prep time and price tier.
- `data/customers.csv`: Customer profiles and order/spend/promotion habits.
- `data/anomaly_truth.csv`: True identifiers of 120 synthetically injected large-basket anomalies.
- `data/interactions.csv`: Sparse user-restaurant ratings; user IDs are not customer IDs.
- `data/tickets.csv`: Synthetic labeled support ticket text.
- `data/help_center.json`: Knowledge-base documents for retrieval in later parts.
- `data/golden_set.json`: Questions and expected documents for retrieval evaluation.
- `data/train.csv`: 80% stratified training split with train-fitted outlier flag; missing values preserved.
- `data/test.csv`: 20% stratified holdout with train-fitted outlier flag; missing values preserved.
- `data/train_imputed.csv`: Training rows with training median/mode imputation.
- `data/test_imputed.csv`: Holdout rows imputed using training median/mode only.
- `src/__init__.py`: Marks `src` as an importable package.
- `src/cleaning.py`: Four cleaning stages, assertions, outlier-flag fitting and train-only imputation.
- `scripts/partA_clean_and_audit.py`: End-to-end Part A generation of splits and statistical tables.
- `reports/partA_data_audit.md`: Actual cleaning counts, validation, descriptive tables, hypothesis tests and confidence interval.
- `requirements.txt`: Dependency versions needed to run the project.
- `.gitignore`: Ignores compiled Python files and other transient local artifacts.

## Notes for downstream modeling

Do not fit an imputer, feature encoder, outlier cutoffs or feature selection step on `data/test.csv`. Fit imputers inside each cross-validation training fold. Do not train using `refund_issued` to predict cancellation. The four split CSVs are shared across all Part B models.



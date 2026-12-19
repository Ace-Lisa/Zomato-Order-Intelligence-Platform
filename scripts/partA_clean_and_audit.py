"""Reproducible Part A audit; run: python scripts/partA_clean_and_audit.py."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cleaning import clean_orders, assert_clean_orders, flag_outliers, impute_train_test, missing_cells, MISSING_COLS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
REPORT = ROOT / 'reports' / 'partA_data_audit.md'
CITIES = ['Bengaluru', 'Mumbai', 'Delhi', 'Hyderabad', 'Pune']
WEATHERS = ['clear', 'rain', 'heavy_rain']
ALPHA = 0.05


def md_table(df, index=False, floatfmt='.6f'):
    # No tabulate dependency needed.
    d = df.reset_index() if index else df.copy()
    cols = [str(k) for k in d.columns]
    lines = ['| ' + ' | '.join(cols) + ' |', '| ' + ' | '.join(['---'] * len(cols)) + ' |']
    for row in d.itertuples(index=False, name=None):
        def fmt(v):
            if pd.isna(v): return 'NA'
            if isinstance(v, (float, np.floating)): return format(v, '.10g' if abs(v) < 0.0001 and v != 0 else floatfmt)
            return str(v).replace('|', '\\|')
        lines.append('| ' + ' | '.join(fmt(v) for v in row) + ' |')
    return '\n'.join(lines)


def assessment(test_name, null, alternate, statistic, pvalue, decision):
    return (f'### {test_name}\n\n- **H0:** {null}\n- **H1:** {alternate}\n'
            f'- **Statistic:** {statistic}\n- **p-value:** {pvalue:.10g}\n'
            f'- **Significance level:** α = {ALPHA:.2f}\n- **Business decision:** {decision}\n')


def main():
    raw = pd.read_csv(DATA/'orders.csv', keep_default_na=False, na_values=[''])
    log = []
    cleaned = clean_orders(raw, log)
    assert_clean_orders(cleaned)
    print('Cleaned row count:', len(cleaned))
    train, test = train_test_split(cleaned, test_size=0.2, random_state=42, stratify=cleaned['cancelled'])
    # Everything below is learned from train, never test. Deliberately preserve missingness in these split files.
    train, test, fences = flag_outliers(train, test)
    train.to_csv(DATA / 'train.csv', index=False)
    test.to_csv(DATA / 'test.csv', index=False)
    log.append(('Outlier flags (train; no rows removed)', len(train), missing_cells(train)))
    log.append(('Outlier flags (test; no rows removed)', len(test), missing_cells(test)))
    imptrain, imptest, medians, mode = impute_train_test(train, test)
    imptrain.to_csv(DATA / 'train_imputed.csv', index=False)
    imptest.to_csv(DATA / 'test_imputed.csv', index=False)
    log.append(('Imputation (train)', len(imptrain), missing_cells(imptrain)))
    log.append(('Imputation (test)', len(imptest), missing_cells(imptest)))

    rest = pd.read_csv(DATA / 'restaurants.csv')
    cust = pd.read_csv(DATA / 'customers.csv').drop(columns=['city'])
    merged = imptrain.merge(rest, on='restaurant_id', how='left', indicator='_merge_restaurant', validate='many_to_one')
    merged = merged.merge(cust, on='customer_id', how='left', indicator='_merge_customer', validate='many_to_one')
    assert not merged['_merge_restaurant'].eq('left_only').any()
    assert not merged['_merge_customer'].eq('left_only').any()
    assert len(merged) == len(imptrain)
    grouped = merged.groupby(['city', 'weather'], observed=True).agg(
        mean_delivery_time_min=('delivery_time_min', 'mean'),
        order_count=('order_id', 'size'), cancellation_rate=('cancelled', 'mean')
    ).reindex(pd.MultiIndex.from_product([CITIES, WEATHERS], names=['city', 'weather']))
    pct = (merged.assign(over60=merged['delivery_time_min'].gt(60))
           .groupby('city')['over60'].mean().reindex(CITIES) * 100)
    pandas_matrix = grouped['mean_delivery_time_min'].unstack('weather').reindex(index=CITIES, columns=WEATHERS).to_numpy()

    # Vectorized NumPy: broadcast masks by city/weather; reductions always over the row axis.
    times = imptrain['delivery_time_min'].to_numpy(dtype=float)
    cities = imptrain['city'].to_numpy()
    weathers = imptrain['weather'].to_numpy()
    city_mask = (cities[:, None] == np.array(CITIES)[None, :])
    weather_mask = (weathers[:, None] == np.array(WEATHERS)[None, :])
    np_pct = 100 * ((times[:, None] > 60) & city_mask).sum(axis=0) / city_mask.sum(axis=0)
    both = city_mask[:, :, None] & weather_mask[:, None, :]
    np_matrix = np.einsum('n,ncw->cw', times, both) / both.sum(axis=0)
    diff_pct = float(np.max(np.abs(np_pct - pct.to_numpy())))
    diff_mean = float(np.max(np.abs(np_matrix - pandas_matrix)))
    assert diff_pct < 1e-6 and diff_mean < 1e-6
    print('Max absolute NumPy vs pandas difference, >60%:', diff_pct)
    print('Max absolute NumPy vs pandas difference, city x weather means:', diff_mean)

    # Raw and deduplicated defect counts before cleaning. "Affected rows" denotes unique rows per dimension.
    dedup = raw.drop_duplicates(keep='first')
    accuracy_mask = dedup['items'].eq(0) | dedup['distance_km'].lt(0)
    completeness_mask = dedup[MISSING_COLS].isna().any(axis=1) | dedup['weather'].eq('NA')
    # Variants: mixed-format dates, INR prefixes, and noncanonical city labels.
    city_standard = dedup['city'].astype(str).str.strip().str.title().replace({'Bangalore': 'Bengaluru'})
    consistency_mask = (dedup['order_ts'].astype(str).str.contains('/') |
                        dedup['order_value_inr'].astype(str).str.startswith('INR ') |
                        dedup['city'].ne(city_standard))
    timestamps = cleaned['order_ts']
    timeliness = int((~timestamps.between('2026-01-01 00:00', '2026-04-30 23:59')).sum())
    quality = pd.DataFrame([
        ['Accuracy', 'Zero items or negative distance (unique rows)', int(accuracy_mask.sum()), '4: remove impossible values'],
        ['Completeness', 'Blank numeric cells or weather encoded as text NA (unique rows)', int(completeness_mask.sum()), '2: convert NA marker; remaining blanks imputed after split (no cleaning-step removal)'],
        ['Consistency', 'Day-first date, INR text, or noncanonical city spelling/case (unique rows)', int(consistency_mask.sum()), '2: strings; 3: explicit date and currency parsing'],
        ['Timeliness', 'Timestamps outside 2026-01-01 through 2026-04-30 or future relative to execution', timeliness, '3: parse; task 3 asserts window (none found if 0)'],
    ], columns=['Dimension', 'Concrete defect', 'Affected rows', 'Cleaning / validation step'])
    # All records are dated in 2026, so compare to actual execution time for future check as well.
    future = int((timestamps > pd.Timestamp.now()).sum())
    quality.loc[quality['Dimension'] == 'Timeliness', 'Affected rows'] = int(((~timestamps.between('2026-01-01 00:00', '2026-04-30 23:59')) | (timestamps > pd.Timestamp.now())).sum())

    skew = pd.DataFrame([
        [c, float(imptrain[c].skew()), float(np.log1p(imptrain[c]).skew())]
        for c in ['delivery_time_min', 'order_value_inr']
    ], columns=['Feature', 'Skewness original', 'Skewness log1p'])
    numerics = imptrain.select_dtypes(include='number').drop(columns=['delivery_time_min'])
    correlations = numerics.corrwith(imptrain['delivery_time_min']).dropna()
    correlations = correlations.loc[correlations.abs().sort_values(ascending=False).head(3).index]
    corr_df = pd.DataFrame({'Feature': correlations.index, 'Pearson r': correlations.values})

    clear = imptrain.loc[imptrain.weather.eq('clear'), 'delivery_time_min'].sample(n=500, random_state=42).to_numpy()
    rain = imptrain.loc[imptrain.weather.eq('rain'), 'delivery_time_min'].sample(n=500, random_state=42).to_numpy()
    sh_clear = stats.shapiro(clear)
    sh_rain = stats.shapiro(rain)
    normal = sh_clear.pvalue >= ALPHA and sh_rain.pvalue >= ALPHA
    if normal:
        comparison = stats.ttest_ind(clear, rain, equal_var=False)
        method = 'Welch independent two-sample t-test (both Shapiro samples non-significant)'
        statistic = f't = {comparison.statistic:.6f}'
    else:
        comparison = stats.mannwhitneyu(clear, rain, alternative='two-sided')
        method = 'Mann-Whitney U (at least one Shapiro sample rejects normality)'
        statistic = f'U = {comparison.statistic:.6f}'
    # Kruskal chosen when Shapiro rejects either sampled weather group, as the task specifies.
    city_groups = [imptrain.loc[imptrain.city.eq(c), 'delivery_time_min'] for c in CITIES]
    if normal:
        city_test = stats.f_oneway(*city_groups)
        city_method, city_stat = 'One-way ANOVA', f'F = {city_test.statistic:.6f}'
    else:
        city_test = stats.kruskal(*city_groups)
        city_method, city_stat = 'Kruskal-Wallis', f'H = {city_test.statistic:.6f}'
    observed = pd.crosstab(imptrain.payment_mode, imptrain.cancelled).reindex(columns=[0, 1], fill_value=0)
    chi2, p_chi2, dof, expected = stats.chi2_contingency(observed)
    exp_table = pd.DataFrame(expected, index=observed.index, columns=observed.columns)
    n = len(imptrain)
    mu, sd = float(imptrain.delivery_time_min.mean()), float(imptrain.delivery_time_min.std(ddof=1))
    margin = 1.96 * sd / np.sqrt(n)
    lower, upper = mu - margin, mu + margin

    blocks = [
        '# Part A: data foundation and statistical audit',
        '\n**Reproducibility:** Run `python data/generate_data.py`, then `python scripts/partA_clean_and_audit.py` from the repository root. All fitted statistics, exploratory results and hypothesis tests use **training orders only**. Test orders are reserved for later modeling evaluation; no test observations are used to fit fences or imputers. Random split seed: 42, stratified on `cancelled`.',
        '\n## Cleaning and preprocessing log',
        md_table(pd.DataFrame(log, columns=['Stage', 'Row count', 'Missing cells (4 tracked columns)'])),
        f'\n**Cleaned rows:** {len(cleaned):,}; split: {len(train):,} train and {len(test):,} test. The split occurs before all training statistics. Outliers are flagged but never removed, capped or modified.',
        f'\n**Train-only value fences:** Q1 - 1.5 x IQR = {fences[0]:.6f}; Q3 + 1.5 x IQR = {fences[1]:.6f}. **Flags:** train = {int(train.is_value_outlier.sum())}, test = {int(test.is_value_outlier.sum())}.',
        f'\n**Train-only imputers:** numeric medians: {medians}; weather mode: `{mode}`. Missing cells after imputation: train = {missing_cells(imptrain)}, test = {missing_cells(imptest)}. The un-imputed split files deliberately retain missingness for pipelines in Part B.',
        '\n## Merge audit and pandas aggregates',
        f'\nRestaurant left_only: {int(merged._merge_restaurant.eq("left_only").sum())}; customer left_only: {int(merged._merge_customer.eq("left_only").sum())}. Both joins validated as many-to-one.',
        '\n### City x weather: average delivery, order count, cancellation rate',
        md_table(grouped.reset_index()),
        '\n### Percent of orders taking over 60 minutes by city',
        md_table(pd.DataFrame({'city': CITIES, 'pct_over_60': pct.to_numpy()})),
        '\n## NumPy validation',
        '\nAll arrays were extracted from the **same imputed training orders** used in the pandas merge. Broadcast Boolean masks and reductions on the row axis; no Python loops over rows.',
        md_table(pd.DataFrame(np_matrix, columns=WEATHERS).assign(city=CITIES)[['city']+WEATHERS]),
        f'\nMax absolute differences: percent over 60 = **{diff_pct:.12g}**; mean time matrix = **{diff_mean:.12g}**. Both < 1e-6 (asserted).',
        '\n## Training-only exploratory analysis',
        '\n### Skewness before and after log1p', md_table(skew),
        '\n### Top three absolute Pearson correlations with delivery time', md_table(corr_df),
        '\n### Data-quality dimensions (unique affected rows in raw deduplicated orders)', md_table(quality),
        f'\nAdditional raw evidence: exact duplicate rows = {int(raw.duplicated().sum())}; initial missing cells = {missing_cells(raw)}; blank missing cells after deduplication = {missing_cells(dedup)}; text `NA` weather markers after deduplication = {int(dedup.weather.eq("NA").sum())}; date strings in day-first format after deduplication = {int(dedup.order_ts.astype(str).str.contains("/").sum())}; timestamps future relative to script execution = {future}.',
        '\n## Hypothesis testing (imputed training orders only)',
        '\n### Shapiro-Wilk pretests (500 random observations per weather group)',
        md_table(pd.DataFrame([
            ['clear', len(clear), sh_clear.statistic, sh_clear.pvalue, 'Reject normality' if sh_clear.pvalue < ALPHA else 'Do not reject normality'],
            ['rain', len(rain), sh_rain.statistic, sh_rain.pvalue, 'Reject normality' if sh_rain.pvalue < ALPHA else 'Do not reject normality'],
        ], columns=['Weather', 'Sample size', 'Shapiro W', 'p-value', 'Decision (alpha = .05)'])),
        f'\n**Test selection:** {method}.',
        assessment('1. Clear versus rain delivery times',
                   'Clear and rainy orders have the same delivery-time distribution (or equal means if t-test used).',
                   'Clear and rainy orders differ in delivery-time distribution (or means if t-test used).',
                   statistic, comparison.pvalue,
                   ('Delivery-time distributions differ between clear and rainy weather.' if comparison.pvalue < ALPHA else 'No statistically detectable clear-versus-rain delivery-time difference in this sample.')),
        assessment(f'2. City delivery times ({city_method})',
                   'Delivery-time distributions are the same in all five cities.' if not normal else 'Mean delivery times are equal in all five cities.',
                   'At least one city differs in delivery-time distribution.' if not normal else 'At least one city mean delivery time differs.',
                   city_stat, city_test.pvalue,
                   ('Delivery performance differs across cities; investigate which locations contribute.' if city_test.pvalue < ALPHA else 'No city-level difference detected at 5% significance.')),
        '### 3. Payment mode versus cancellation (chi-square independence)',
        '\n**Observed frequency table:**', md_table(observed.rename_axis('payment_mode').reset_index()),
        '\n**Expected frequency table under H0:**', md_table(exp_table.rename_axis('payment_mode').reset_index()),
        assessment('Chi-square test', 'Payment mode and cancellation status are independent.',
                   'Payment mode and cancellation status are associated.',
                   f'chi-square = {chi2:.6f}; df = {dof}', p_chi2,
                   ('Cancellation rates are associated with payment method.' if p_chi2 < ALPHA else 'There is no detectable association between payment method and cancellation.')),
        '\nAn observed association does **not** establish causation because other factors, such as order value, location and customer behavior, may influence both payment choice and cancellation.',
        '### 4. Mean delivery-time 95% confidence interval',
        f'\nSample mean = **{mu:.6f}** min; sample standard deviation = **{sd:.6f}** min; n = **{n}**; standard-error formula: x-bar +/- 1.96 x s / sqrt(n). Margin = **{margin:.6f}** min; **95% CI = [{lower:.6f}, {upper:.6f}] min**.',
        '\nInterpretation: Over repeated random samples, approximately 95% of intervals computed by this procedure would include the true population mean delivery time; this does not assign a 95% probability to the fixed unknown mean.',
        '\n**Type I error (test 1):** Conclude that weather groups differ when they actually do not. **Type II error (test 1):** Fail to detect a real delivery-time difference between weather groups.',
    ]
    REPORT.write_text('\n\n'.join(blocks) + '\n', encoding='utf-8')
    print('Outliers: train', int(train.is_value_outlier.sum()), 'test', int(test.is_value_outlier.sum()))
    print('Audit written:', REPORT)

if __name__ == '__main__': main()

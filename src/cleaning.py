"""Auditable, order-preserving cleaning and train-only preprocessing for Part A."""
from pathlib import Path
import numpy as np
import pandas as pd

MISSING_COLS = ['distance_km', 'prep_time_min', 'rider_load', 'weather']
CITIES = {'Bengaluru', 'Mumbai', 'Delhi', 'Hyderabad', 'Pune'}


def missing_cells(df):
    return int(df[MISSING_COLS].isna().sum().sum())

def clean_orders(df, log=None):
    """Apply exactly four cleaning operations in the specified order.
    The optional log is a list of (stage, row_count, missing_cell_count).
    """
    x = df.copy()
    def record(stage):
            if log is not None:
                log.append((stage, len(x), missing_cells(x)))
    record('Raw input')
    x = x.drop_duplicates(keep='first').copy()
    record('Cleaning step 1: exact duplicates')
    
    for col in x.select_dtypes(include=['object', 'string']).columns:
        x[col] = x[col].str.strip() if x[col].map(lambda v: isinstance(v, str)).all() else x[col].map(lambda v: v.strip() if isinstance(v, str) else v)
    x['city'] = x['city'].str.title().replace({'Bangalore': 'Bengaluru'})
    x['weather'] = x['weather'].replace({'NA': np.nan})
    record('Cleaning step 2: standardise strings / weather NA')

    x['order_value_inr'] = pd.to_numeric(x['order_value_inr'].astype(str).str.replace(r'(?i)^INR\s*', '', regex=True).str.replace(',', '', regex=False), errors='raise').astype(float)
    # Explicitly distinguish ISO from day-first; never use mixed inference.
    raw_ts = x['order_ts'].astype(str)
    iso = raw_ts.str.match(r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$')
    dmy = raw_ts.str.match(r'^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$')
    assert (iso | dmy).all(), 'Unexpected timestamp format'
    parsed = pd.Series(pd.NaT, index=x.index, dtype='datetime64[ns]')
    parsed.loc[iso] = pd.to_datetime(raw_ts.loc[iso], format='%Y-%m-%d %H:%M', errors='raise')
    parsed.loc[dmy] = pd.to_datetime(raw_ts.loc[dmy], format='%d/%m/%Y %H:%M', errors='raise')
    x['order_ts'] = parsed
    record('Cleaning step 3: numeric / timestamp types')

    x = x.loc[(x['items'] != 0) & (x['distance_km'].isna() | (x['distance_km'] >= 0))].copy()
    record('Cleaning step 4: impossible values')
    return x

def assert_clean_orders(x):
    assert not x.duplicated().any(), 'Duplicate rows remain'
    assert set(x['city'].unique()) == CITIES, 'Unexpected city values'
    assert x['items'].ge(1).all(), 'Nonpositive items remain'
    assert x['distance_km'].dropna().gt(0).all(), 'Nonpositive distances remain'
    assert x['order_ts'].notna().all(), 'Unparsed timestamps remain'
    assert x['order_ts'].between(pd.Timestamp('2026-01-01 00:00'), pd.Timestamp('2026-04-30 23:59')).all(), 'Order timestamp out of range'
    assert pd.api.types.is_numeric_dtype(x['order_value_inr']), 'Order value must be numeric'
    assert x['order_value_inr'].notna().all(), 'Order value conversion failed'


def flag_outliers(train, test):
    """Fit Tukey fences on train only and flag both. Returns two frames and fences."""
    q1, q3 = train['order_value_inr'].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)
    def add_flags(frame):
        out = frame.copy()
        out['is_value_outlier'] = ((out['order_value_inr'] < lo) | (out['order_value_inr'] > hi)).astype(int)
        return out
    return add_flags(train), add_flags(test), (lo, hi)


def impute_train_test(train, test):
    """Learn median/mode on train only, then apply unchanged to both sets."""
    medians = {c: float(train[c].median()) for c in MISSING_COLS[:-1]}
    weather_mode = str(train['weather'].mode(dropna=True).iloc[0])
    def impute(frame):
        out = frame.copy()
        for col, median in medians.items():
            out[col] = out[col].fillna(median)
        out['weather'] = out['weather'].fillna(weather_mode)
        assert out.isna().sum().sum() == 0, 'Missing values after imputation'
        return out
    return impute(train), impute(test), medians, weather_mode

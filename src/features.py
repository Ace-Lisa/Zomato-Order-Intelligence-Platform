"""Stable, pickleable ETA feature engineering with train-frozen restaurant counts."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUMERIC = ['distance_km','prep_time_min','rider_load','items','order_value_inr','promo_used','rating','avg_prep_min','price_tier','restaurant_freq','hour_sin','hour_cos','peak_hour','distance_rain']
CATEGORICAL = ['city','weather','payment_mode','cuisine','distance_band']


def build_features(df, freq_counts):
    """No target use; frequency-count dictionary always supplied by training routine."""
    x = df.copy()
    rest = pd.read_csv(Path(__file__).resolve().parents[1] / 'data' / 'restaurants.csv')
    x = x.merge(rest,on='restaurant_id',how='left',validate='many_to_one',sort=False)
    ts = pd.to_datetime(x['order_ts'], format='%Y-%m-%d %H:%M:%S', errors='raise')
    hour = ts.dt.hour
    x['hour_sin'] = np.sin(2*np.pi*hour/24)
    x['hour_cos'] = np.cos(2*np.pi*hour/24)
    x['peak_hour'] = hour.between(19,21).astype(int)
    x['restaurant_freq'] = x['restaurant_id'].map(freq_counts).fillna(0).astype(float)
    x['distance_rain'] = x['distance_km'] * x['weather'].isin(['rain','heavy_rain']).astype(float)
    x['distance_band'] = pd.cut(x['distance_km'],bins=[-np.inf,3,7,np.inf],labels=['short','medium','long']).astype(object)
    x['distance_band'] = x['distance_band'].fillna('missing')
    return x[NUMERIC+CATEGORICAL]


def make_preprocessing(linear=True):
    num=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())])
    cat=Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(drop='first' if linear else None,handle_unknown='ignore',sparse_output=False))])
    return ColumnTransformer([('num',num,NUMERIC),('cat',cat,CATEGORICAL)],sparse_threshold=0)


def pipeline(estimator,freq_counts,linear=True,resampler=None):
    return Pipeline([('features',FunctionTransformer(build_features,kw_args={'freq_counts':freq_counts})),('preprocess',make_preprocessing(linear)),('model',estimator)])

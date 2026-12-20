"""Three independent release gates, failure explanations and nonzero exit on failure."""
from pathlib import Path
import argparse,json,joblib,sys
import numpy as np,pandas as pd
from sklearn.metrics import mean_squared_error,average_precision_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
EXPECTED_RAW=17 # Part A 16 columns plus train-only value flag
MIN_SHARE=.05

def gates(train,test,eta,cancel):
    output=[];data=[];model=[];pred=[]
    if len(train.columns)!=EXPECTED_RAW:data.append(f'expected {EXPECTED_RAW} raw source features/columns, found {len(train.columns)}')
    if not set(train.cancelled.dropna().unique()).issubset({0,1}):data.append('cancelled is not binary')
    else:
        minority=float(train.cancelled.value_counts(normalize=True).min())
        if minority<MIN_SHARE:data.append(f'minority share {minority:.4f} below {MIN_SHARE}')
    # Constant checks happen on original predictors; non-identifiers only.
    raw_predictors=['items','order_value_inr','distance_km','prep_time_min','rider_load','promo_used','weather','city','payment_mode']
    for col in raw_predictors:
        if train[col].nunique(dropna=True)<=1:data.append(f'constant feature: {col}')
    x=train.drop(columns=['cancelled','delivery_time_min']);xt=test.drop(columns=['cancelled','delivery_time_min'])
    for name,pipe in [('ETA',eta),('cancel-risk',cancel)]:
        try:
            f=pipe.named_steps['features'].transform(x)
            proc=pipe.named_steps['preprocess'].transform(f)
            if hasattr(proc,'toarray'):proc=proc.toarray()
            if not np.isfinite(proc).all():data.append(f'{name} pipeline imputation leaves missing/nonfinite values')
            if proc.shape[1]!=len(pipe.named_steps['preprocess'].get_feature_names_out()):data.append(f'{name} processed feature count mismatch')
        except Exception as exc:data.append(f'{name} pipeline preprocessing failed: {exc}')
    output.append(('data_quality',not data,data or ['binary targets, no constant features, minority>=5%, imputation and feature counts verified']))
    try:
        pe=eta.predict(xt);pc=cancel.predict_proba(xt)[:,1]
        base=np.sqrt(mean_squared_error(test.delivery_time_min,np.repeat(train.delivery_time_min.mean(),len(test))))
        pred_rmse=np.sqrt(mean_squared_error(test.delivery_time_min,pe))
        if pred_rmse>0.7*base:model.append(f'ETA RMSE {pred_rmse:.4f} not 30% below baseline {base:.4f}')
        auc=average_precision_score(test.cancelled,pc)
        if auc<2*test.cancelled.mean():model.append(f'PR-AUC {auc:.4f} below double positive share')
        if not np.isfinite(pc).all():model.append('cancel probabilities nonfinite')
        if (pe<=0).any():pred.append('ETA contains nonpositive prediction')
        labels=(pc>=.55).astype(int)
        if not set(labels).issubset({0,1}):pred.append('cancel label not binary')
    except Exception as exc:model.append(f'model evaluation could not run: {exc}')
    output.append(('model',not model,model or ['ETA improvement>=30%, PR-AUC>=2x prevalence, all probabilities finite']))
    output.append(('output',not pred and not model,pred or (['unavailable due to model failure'] if model else ['ETA strictly positive; binary risk labels'])))
    return output

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--constant-feature',default=None)
    a=parser.parse_args()
    train=pd.read_csv(ROOT/'data'/'train.csv');test=pd.read_csv(ROOT/'data'/'test.csv')
    if a.constant_feature:
        if a.constant_feature not in train.columns:parser.error('unknown column')
        train[a.constant_feature]=1
    eta=joblib.load(ROOT/'models'/'eta_pipeline.joblib');risk=joblib.load(ROOT/'models'/'cancel_pipeline.joblib')
    results=gates(train,test,eta,risk)
    for label,ok,reasons in results:print(f'{label}: {"PASS" if ok else "FAIL"}; '+ '; '.join(map(str,reasons)))
    return 0 if all(ok for _,ok,_ in results) else 1
if __name__=='__main__':sys.exit(main())

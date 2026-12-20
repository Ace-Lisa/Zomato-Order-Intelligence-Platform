"""Stage 1 only. No tuning/selection uses test. Run from any cwd."""
from pathlib import Path
import sys, json, hashlib, warnings
import numpy as np
import pandas as pd
import joblib
from scipy.stats import randint, uniform
from sklearn.base import clone
from sklearn.linear_model import LinearRegression,Ridge,Lasso,ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold,train_test_split,cross_val_score,GridSearchCV,RandomizedSearchCV
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from sklearn.inspection import permutation_importance
from sklearn.dummy import DummyRegressor
from xgboost import XGBRegressor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.features import pipeline,NUMERIC,CATEGORICAL

ROOT=Path(__file__).resolve().parents[1]
RD=ROOT/'reports'/'partB_eta_model.md'; LOG=ROOT/'experiments'/'experiment_log.csv'
DATA=ROOT/'data'; MODEL=ROOT/'models'/'eta_pipeline.joblib'
CV=KFold(n_splits=5,shuffle=True,random_state=42)

def rmse(y,p):return float(np.sqrt(mean_squared_error(y,p)))
def md(df):return df.to_markdown(index=False,floatfmt='.6f')
def js(v):return json.dumps(v,sort_keys=True,default=str)

def main():
    warnings.filterwarnings('ignore',message='Found unknown categories')
    train=pd.read_csv(DATA/'train.csv'); test=pd.read_csv(DATA/'test.csv')
    assert len(train)==9568 and len(test)==2392
    version=hashlib.sha256((DATA/'train.csv').read_bytes()).hexdigest()
    counts={int(k):int(v) for k,v in train.restaurant_id.value_counts().to_dict().items()}
    A,B=train_test_split(train,test_size=.2,random_state=42)
    X=train.drop(columns=['delivery_time_min']);y=train.delivery_time_min
    X_A=A.drop(columns=['delivery_time_min']); y_A=A.delivery_time_min
    X_B=B.drop(columns=['delivery_time_min']); y_B=B.delivery_time_min
    X_test=test.drop(columns=['delivery_time_min']);y_test=test.delivery_time_min
    runs=[]; nrun=0; scores=[]
    def evaluate(name,est,linear=True,params=None,nfold=5,record=True):
        nonlocal nrun
        pipe=pipeline(est,counts,linear)
        cv=CV if nfold==5 else KFold(n_splits=nfold,shuffle=True,random_state=42)
        losses=-cross_val_score(pipe,X,y,cv=cv,scoring='neg_root_mean_squared_error',n_jobs=1)
        fit=clone(pipe).fit(X_A,y_A)
        val=rmse(y_B,fit.predict(X_B))
        row=dict(run_id=f'RUN{nrun+1:03d}',model=name,data_version=version,params_json=js(params if params is not None else est.get_params()),cv_rmse_mean=float(losses.mean()),cv_rmse_std=float(losses.std()),val_rmse=val,test_rmse=np.nan,test_mae=np.nan,test_r2=np.nan,notes='CV whole train; validation fit 80% only')
        if record:
            nrun+=1;runs.append(row)
        return row,fit
    base=DummyRegressor(strategy='mean').fit(X,y);baseline=rmse(y_test,base.predict(X_test))
    linear_row,linear_fit=evaluate('LinearRegression',LinearRegression())
    k_rows=[]
    for k in range(3,32,2):
        r,_=evaluate('KNN',KNeighborsRegressor(n_neighbors=k,algorithm='auto',n_jobs=1),params={'n_neighbors':k})
        k_rows.append([k,r['cv_rmse_mean'],r['cv_rmse_std'],r['val_rmse']])
    alphas=np.logspace(-3,3,8)
    reg_rows=[];reg_best={}
    for name,cls in [('Ridge',Ridge),('Lasso',Lasso),('ElasticNet',ElasticNet)]:
        results=[]
        for alpha in alphas:
            args={'alpha':float(alpha)}
            if name!='Ridge':args['max_iter']=5000
            if name=='ElasticNet':args['l1_ratio']=0.5
            row,fit=evaluate(name,cls(**args),params=args)
            results.append(row)
            reg_rows.append([name,float(alpha),row['cv_rmse_mean'],row['val_rmse']])
        best=min(results,key=lambda r:r['cv_rmse_mean'])
        arg=json.loads(best['params_json'])
        reg_best[name]=(best,cls(**arg))
    # Exhaustive grid search on training, with all 8 candidates already individually logged above.
    grid=GridSearchCV(pipeline(Ridge(),counts),{'model__alpha':[float(a) for a in alphas]},scoring='neg_root_mean_squared_error',cv=CV,n_jobs=1,refit=True)
    grid.fit(X,y)
    assert np.isclose(float(grid.best_params_['model__alpha']),float(json.loads(reg_best['Ridge'][0]['params_json'])['alpha']))
    # Randomized search, 20 actual sampled configurations, 3fold for affordable run time.
    rf_base=RandomForestRegressor(random_state=42,n_jobs=1)
    search=RandomizedSearchCV(pipeline(rf_base,counts,linear=False),{
        'model__n_estimators':[8,12,16], 'model__max_depth':[4,5,6],
        'model__min_samples_leaf':[8,12,20],'model__max_features':[0.65,0.9,1.0]
    },n_iter=20,random_state=42,scoring='neg_root_mean_squared_error',cv=KFold(3,shuffle=True,random_state=42),n_jobs=1,refit=False)
    search.fit(X,y)
    random_rows=[]
    for ix,p in enumerate(search.cv_results_['params']):
        params={key.replace('model__',''):val for key,val in p.items()}
        model=RandomForestRegressor(random_state=42,n_jobs=1,**params)
        fit=pipeline(model,counts,False).fit(X_A,y_A)
        v=rmse(y_B,fit.predict(X_B))
        nrun+=1
        row=dict(run_id=f'RUN{nrun:03d}',model='RandomForest',data_version=version,params_json=js(params),cv_rmse_mean=float(-search.cv_results_['mean_test_score'][ix]),cv_rmse_std=float(search.cv_results_['std_test_score'][ix]),val_rmse=v,test_rmse=np.nan,test_mae=np.nan,test_r2=np.nan,notes='RandomizedSearchCV 3 folds; validation 80/20')
        runs.append(row);random_rows.append(row)
    best_rf=min(random_rows,key=lambda r:r['cv_rmse_mean'])
    best_rf_par=json.loads(best_rf['params_json'])
    rf_model=RandomForestRegressor(**best_rf_par,random_state=42,n_jobs=1,oob_score=True,bootstrap=True)
    rf_fit=pipeline(rf_model,counts,False).fit(X_A,y_A)
    rf_oob=float(rf_fit.named_steps['model'].oob_score_)
    rf_val_r2=r2_score(y_B,rf_fit.predict(X_B))
    # Early-stopping fit uses ONLY eta validation split; never placed in CV.
    xgb_pre=pipeline(XGBRegressor(n_estimators=500,max_depth=4,learning_rate=.05,subsample=.9,colsample_bytree=.9,objective='reg:squarederror',random_state=42,n_jobs=1,tree_method='hist',early_stopping_rounds=25,eval_metric='rmse'),counts,False)
    xgb_feat=xgb_pre.named_steps['features']; xgb_proc=xgb_pre.named_steps['preprocess']
    XA=xgb_proc.fit_transform(xgb_feat.transform(X_A));XB=xgb_proc.transform(xgb_feat.transform(X_B))
    xgb=xgb_pre.named_steps['model'];xgb.fit(XA,y_A,eval_set=[(XB,y_B)],verbose=False)
    xgb_best_iteration=int(xgb.best_iteration)
    xgb_val=rmse(y_B,xgb.predict(XB))
    nrun+=1
    runs.append(dict(run_id=f'RUN{nrun:03d}',model='XGBoostEarlyStopping',data_version=version,params_json=js({'max_depth':4,'learning_rate':.05,'best_iteration':xgb_best_iteration,'early_stopping_rounds':25}),cv_rmse_mean=np.nan,cv_rmse_std=np.nan,val_rmse=xgb_val,test_rmse=np.nan,test_mae=np.nan,test_r2=np.nan,notes='Validation-only diagnostic: no CV or test, early stopping on fixed ETA validation'))
    # Importance derived from the RF fitted only on eta training subset.
    names=rf_fit.named_steps['preprocess'].get_feature_names_out()
    imp=rf_fit.named_steps['model'].feature_importances_
    imp_pred=pd.DataFrame({'feature':names,'importance':imp}).sort_values('importance',ascending=False).head(5)
    perm=permutation_importance(rf_fit,X_B,y_B,n_repeats=3,random_state=42,scoring='neg_root_mean_squared_error',n_jobs=1)
    perm_pred=pd.DataFrame({'feature':X_B.columns,'rmse_increase':perm.importances_mean}).sort_values('rmse_increase',ascending=False).head(5)
    # Check rank using pipeline-fitted linear design, including the intercept column.
    pre=linear_fit.named_steps['preprocess']; z=pre.transform(linear_fit.named_steps['features'].transform(X_A))
    if hasattr(z,'toarray'):z=z.toarray()
    rank=int(np.linalg.matrix_rank(np.column_stack([np.ones(len(z)),z])))
    total=int(z.shape[1]+1)
    print('Linear rank / columns with intercept:',rank,'/',total)
    coef=pd.Series(linear_fit.named_steps['model'].coef_,index=pre.get_feature_names_out())
    coef=coef.loc[coef.abs().sort_values(ascending=False).head(3).index]
    lasso_choice=reg_best['Lasso'][1]
    lasso_fit=pipeline(lasso_choice,counts).fit(X_A,y_A)
    lasso_names=lasso_fit.named_steps['preprocess'].get_feature_names_out()
    lasso_zero=[str(n) for n,c in zip(lasso_names,lasso_fit.named_steps['model'].coef_) if c==0]
    # Winner chosen from CV alone; test is read above but never used in fitting, picking, or tuning.
    candidates=[{'name':'LinearRegression','row':linear_row,'est':LinearRegression(),'linear':True}]
    candidates += [{'name':'KNN','row':r,'est':KNeighborsRegressor(n_neighbors=int(json.loads(r['params_json'])['n_neighbors'])),'linear':True} for r in runs if r['model']=='KNN']
    candidates += [{'name':name,'row':choice[0],'est':choice[1],'linear':True} for name,choice in reg_best.items()]
    candidates += [{'name':'RandomForest','row':best_rf,'est':RandomForestRegressor(**best_rf_par,random_state=42,n_jobs=1),'linear':False}]
    winner=min(candidates,key=lambda k:k['row']['cv_rmse_mean'])
    final_pipe=pipeline(winner['est'],counts,winner['linear']).fit(X,y)
    pred=final_pipe.predict(X_test);test_rmse=rmse(y_test,pred);test_mae=mean_absolute_error(y_test,pred);test_r2=r2_score(y_test,pred)
    assert rank==total,f'Rank deficient: {rank}/{total}'
    final_row=winner['row'].copy();final_row.update(run_id='FINAL',test_rmse=test_rmse,test_mae=test_mae,test_r2=test_r2,notes='Chosen by CV; only final row evaluates holdout; validation score from 80/20 train fit')
    runs.append(final_row)
    fields=['run_id','model','data_version','params_json','cv_rmse_mean','cv_rmse_std','val_rmse','test_rmse','test_mae','test_r2','notes']
    records=pd.DataFrame(runs)[fields]
    assert len(records)>=12 and records.run_id.eq('FINAL').sum()==1 and records.test_rmse.notna().sum()==1
    assert records.data_version.nunique()==1 and records.data_version.iloc[0]==version
    records.to_csv(LOG,index=False)
    joblib.dump(final_pipe,MODEL,compress=3)
    model_hash=hashlib.sha256(MODEL.read_bytes()).hexdigest(); bytes_size=MODEL.stat().st_size
    assert bytes_size<25_000_000
    loaded=joblib.load(MODEL);assert np.allclose(loaded.predict(X_test.head(5)),pred[:5])
    # Test segmentation is strictly reporting, after the winner is frozen.
    residual=y_test.to_numpy()-pred
    samples=test[['city','distance_km']].copy();samples['actual']=y_test.values;samples['pred']=pred;samples['residual']=residual
    def grouped_metrics(group):
        return pd.Series({'n':len(group),'rmse_min':rmse(group.actual,group.pred),'residual_std_min':group.residual.std(ddof=1)})
    bycity=samples.groupby('city').apply(grouped_metrics).reset_index()
    samples['distance_segment']=pd.cut(samples.distance_km,bins=[-np.inf,3,7,np.inf],labels=['short (<=3 km)','medium (>3 to 7 km)','long (>7 km)']).astype(object).fillna('distance missing')
    bydistance=samples.groupby('distance_segment').apply(grouped_metrics).reset_index()
    bydistance['order']=bydistance.distance_segment.map({'short (<=3 km)':0,'medium (>3 to 7 km)':1,'long (>7 km)':2,'distance missing':3});bydistance=bydistance.sort_values('order').drop(columns='order')
    lowest=bydistance.loc[bydistance.rmse_min.idxmax(),'distance_segment']
    reduction=100*(1-test_rmse/baseline)
    lin_coefs=pd.DataFrame({'feature':coef.index,'coefficient_min_per_scaled_unit':coef.values})
    summary=pd.DataFrame([{'criterion':z['name'],'CV RMSE':z['row']['cv_rmse_mean'],'val RMSE':z['row']['val_rmse']} for z in candidates]).sort_values('CV RMSE')
    report=f'''# Part B, Stage 1: delivery-time ETA regression

## Business framing and protocol

**Target:** `delivery_time_min` (continuous regression). **Primary unit:** root mean squared error (RMSE), minutes. The operational objective is to display an estimate customers can trust; large errors matter more under squared loss. Constant baseline predicts **the mean of the full training target** for every test order. Baseline held-out RMSE **{baseline:.6f} minutes**. Required improvement **at least 30%** (RMSE ≤ {baseline*.7:.6f} min). Final chosen model: **{winner['name']}**, chosen only by training cross-validation. Its held-out RMSE **{test_rmse:.6f} min**, MAE **{test_mae:.6f} min**, R² **{test_r2:.6f}**; improvement **{reduction:.2f}%**, **{'PASS' if reduction>=30 else 'FAIL'}**.

All preprocessing is inside a saved pipeline. Split: existing Part A stratified seed-42 training/test; separate **ETA validation split** is `train_test_split(train, test_size=0.2, random_state=42)` and is reused for every `val_rmse`, RF OOB comparison and XGBoost early stopping. Regularization and KNN use shuffled fivefold CV seed 42; randomized search uses threefold CV seed 42. Final holdout was evaluated only after selecting a single estimator. Model weights, imputations, scales and one-hot categories come from the corresponding fit subsets, never the test. Restaurant **frequency counts are target-free**, frozen once from the entire Part A training set, and embedded via the pipeline's first `FunctionTransformer(build_features, kw_args={{"freq_counts":freq_counts}})`; unknown IDs get count 0.

## Feature engineering and leakage register

Restaurant metadata join: `restaurant_id` -> `restaurants.csv`; timestamp -> hour, peak (19-21), sinusoidal hour sine/cosine; restaurant training-order count; distance x rain indicator; distance bin (≤3, 3-7, >7 km, plus missing). Continuous variables median-imputed and scaled, categoricals mode-imputed and one-hot encoded. Linear regressors use `OneHotEncoder(drop="first", handle_unknown="ignore")`, trees keep every category. Rank with intercept on the ETA-fitting subtraining design: **{rank}/{total}** (full rank). The reference category for each dummy is the lexicographically first observed category; these are { {col:list(linear_fit.named_steps['preprocess'].named_transformers_['cat'].named_steps['encode'].categories_[i])[0] for i,col in enumerate(CATEGORICAL)} }.

| Raw column excluded from ETA predictor | Why |
|---|---|
| `order_id` | Identifier, no stable causal predictive meaning; risks memorization. |
| `customer_id` | Identifier, unsuitable for serving/generalization; customer attributes intentionally not joined. |
| `restaurant_id` | Identifier removed after mapping to frozen count and safe restaurant metadata. |
| `order_ts` | Raw timestamp replaced by hour-based transformations. |
| `delivery_time_min` | Target leakage: the outcome to predict. |
| `cancelled` | Other post-order outcome, not reliably available at quote time. |
| `refund_issued` | Subsequent event, direct target leakage of cancellation. |
| `is_value_outlier` | Train-derived post-hoc audit flag not part of original orders; avoid serving dependence. |

**Operational timing assumption:** This is an **in-progress ETA refresh** after restaurant acceptance and rider assignment. `prep_time_min` (current estimated preparation time) and `rider_load` (dispatch load) are **kept**, assuming both are available at refresh time. They must be excluded or replaced with real-time forecasts for an initial checkout quote; Part E must collect them for refresh inference. `order_value_inr`, items, payment mode and promo usage are assumed available for that same post-checkout refresh. Restaurant catalog measurements are assumed persisted at inference time.

## Models and validation

### KNN: 5-fold training CV across every odd k from 3 to 31

{md(pd.DataFrame(k_rows,columns=['k','cv_rmse_mean','cv_rmse_std','val_rmse']))}

### Largest three linear coefficients (standardized numeric units; categorical coefficients relative to indicated dropped category)

{md(lin_coefs)}

Numeric coefficient means **minutes of ETA change for a one-training-standard-deviation increase**, holding other variables fixed; for a dummy it reflects minutes relative to the previously named omitted level, not an absolute effect. Coefficients are associations and should not be interpreted causally.

### Regularization: 8-point logarithmic penalty grid (fivefold CV per value)

{md(pd.DataFrame(reg_rows,columns=['model','alpha','cv_rmse','val_rmse']))}

Best values by training CV: {', '.join(name+' alpha='+str(json.loads(r['params_json'])['alpha']) for name,(r,_) in reg_best.items())}. **Lasso exact zeros** (fit on the 80% ETA subtraining partition at its CV-selected alpha): **{len(lasso_zero)}**, namely {', '.join('`'+z+'`' for z in lasso_zero) if lasso_zero else 'none'}. A zero dummy means no difference from its baseline conditional on other features. The L1 constraint can move coefficients to exactly zero at the optimum; Ridge's smooth L2 shrinkage generally makes coefficients small, not exactly zero. Ridge was also tuned with an **exhaustive GridSearchCV** over all eight alphas; optimum matched individual CV.

### Random forest, XGBoost and independent model comparison

RF OOB R² **{rf_oob:.6f}**, RF ETA validation R² **{rf_val_r2:.6f}** (same fixed 80/20 split). XGBoost validation-only early stopping: **best iteration {xgb_best_iteration}**, validation RMSE **{xgb_val:.6f} minutes**; early stopping is **never used in a cross-validated estimator**. All 20 RandomizedSearchCV forest sets have rows in `experiments/experiment_log.csv`. XGBoost is a challenger checked on validation, not a CV-based winner. Random-forest held-out test R² is deliberately omitted to honor the stricter single-final-test protocol.

**RF impurity importance (top five preprocessed features):**

{md(imp_pred)}

**RF permutation importance (top five original raw columns, validation RMSE increase):**

{md(perm_pred)}

Impurity importance attributes split improvements to individual encoded columns and can favor high-cardinality or continuous variables; permutation importance instead measures the validation-performance impact of disrupting a raw input (and can dilute importance for correlated features).

**Training CV model leaders:**

{md(summary.head(12))}

## Experiment tracking and final holdout

All **{len(records)}** rows available in `experiments/experiment_log.csv`. The required training file's **SHA-256** is `{version}` (same in every row). `val_rmse` always refers to an estimator fit on the fixed 80% ETA subtraining partition; the **FINAL** row uses the chosen configuration's value before full-training refit. Only `FINAL` contains non-null test metrics. One final evaluation was used for selection-independent model assessment; the constant baseline's test RMSE shown above is descriptive, not a selection criterion.

## Test residuals and slices (reporting only)

Actual minus predicted mean **{residual.mean():.6f} min**, standard deviation **{residual.std(ddof=1):.6f} min**. The typical absolute estimate error (MAE) is **{test_mae:.2f} minutes**; RMSE is **{test_rmse:.2f} minutes** and emphasizes large misses.

**By city**

{md(bycity)}

**By distance band** (3 km and 7 km cutpoints; missing distance excluded from numeric bands and measured separately)

{md(bydistance)}

Error spread in the distance bands should inform wider displayed ETA windows for segments with higher residual SD, rather than displaying false precision. The **least reliable RMSE distance segment here is {lowest}**. This model assumes observed preparation estimates and live rider loads are actually available when refreshed; its accuracy would degrade if used before those inputs exist. Weather and travel disruptions are only coarsely represented, so uncertainty can be understated in adverse conditions.

## Export and safety

Final pipeline saved at `models/eta_pipeline.joblib`, size **{bytes_size:,} bytes** ({bytes_size/1e6:.3f} MB, below 25 MB), **SHA-256 `{model_hash}`**. Successfully reloaded and predicted five holdout rows. **Never load a joblib/pickle model from an untrusted source** because deserialization can execute arbitrary code.
'''
    RD.write_text(report, encoding="utf-8")
    print('FINAL',winner['name'],'baseline',baseline,'RMSE',test_rmse,'MAE',test_mae,'R2',test_r2,'improvement',reduction)
    print('joblib',bytes_size,'bytes',model_hash)

if __name__=='__main__':main()

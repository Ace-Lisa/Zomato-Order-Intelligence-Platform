"""Leakage-controlled Stage 2 analysis. All model/threshold decisions use training only."""
from pathlib import Path
import sys,json,hashlib,warnings
import numpy as np,pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier,export_text
from sklearn.model_selection import StratifiedKFold,cross_validate,cross_val_predict
from sklearn.metrics import (accuracy_score,confusion_matrix,precision_score,recall_score,f1_score,average_precision_score,roc_auc_score)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import shap,joblib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.features import pipeline
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'; REPORT=ROOT/'reports'/'partB_cancel_risk.md'; MODEL=ROOT/'models'/'cancel_pipeline.joblib'
CV=StratifiedKFold(5,shuffle=True,random_state=42)

def md(x):return x.to_markdown(index=False,floatfmt='.6f')
def metrics(y,p,threshold=.5):
    pred=(np.asarray(p)>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    precision=tp/(tp+fp) if tp+fp else 0.
    recall=tp/(tp+fn) if tp+fn else 0.
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.
    assert abs(precision-precision_score(y,pred,zero_division=0))<1e-12
    assert abs(recall-recall_score(y,pred,zero_division=0))<1e-12
    assert abs(f1-f1_score(y,pred,zero_division=0))<1e-12
    cost=(120*fn+15*fp)/len(y)*1000
    return {'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp),'precision':precision,'recall':recall,'F1':f1,'cost_INR_per_1000':cost}
def main():
    warnings.filterwarnings('ignore',message='Found unknown categories')
    t=pd.read_csv(DATA/'train.csv');u=pd.read_csv(DATA/'test.csv')
    assert len(t)==9568 and len(u)==2392
    X=t.drop(columns=['cancelled']);y=t.cancelled.astype(int)
    Xt=u.drop(columns=['cancelled']);yt=u.cancelled.astype(int)
    counts={int(k):int(v) for k,v in t.restaurant_id.value_counts().to_dict().items()}
    nneg=int((y==0).sum());npos=int((y==1).sum());weight=nneg/npos
    def logistic(balance=None):return LogisticRegression(max_iter=800,class_weight=balance,random_state=42)
    # Reporting-only leakage demonstration: append hindsight columns after otherwise-safe transformation.
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    from src.features import build_features,make_preprocessing
    engineered=build_features(X,counts);engineered_test=build_features(Xt,counts)
    transform=make_preprocessing(linear=True).fit(engineered)
    z=transform.transform(engineered);zt=transform.transform(engineered_test)
    extra=np.column_stack([t.refund_issued,t.delivery_time_min]);extra_test=np.column_stack([u.refund_issued,u.delivery_time_min])
    leaky=logistic().fit(np.column_stack([z,extra]),y)
    leakage_auc=roc_auc_score(yt,leaky.predict_proba(np.column_stack([zt,extra_test]))[:,1])
    print('Leaky ROC AUC (diagnostic only):',leakage_auc)
    # Default and class-weighted logistic are diagnostics reported at 0.5; not model selection.
    base=pipeline(logistic(),counts,True).fit(X,y)
    weighted=pipeline(logistic('balanced'),counts,True).fit(X,y)
    pbase=base.predict_proba(Xt)[:,1];pweight=weighted.predict_proba(Xt)[:,1]
    mb=metrics(yt,pbase);mw=metrics(yt,pweight)
    print('Hand precision/recall/F1 assertions passed for both logistic models.')
    five=pd.DataFrame({'order_id':u.order_id.iloc[:5].values,'actual':yt.iloc[:5].values,'prob_default':pbase[:5],'prediction_default':(pbase[:5]>=.5).astype(int),'prob_weighted':pweight[:5],'prediction_weighted':(pweight[:5]>=.5).astype(int)})
    approaches={
      'Logistic default':pipeline(logistic(),counts,True),
      'Logistic class-weighted':pipeline(logistic('balanced'),counts,True),
      'Logistic SMOTE in fold':pipeline(logistic(),counts,True,SMOTE(random_state=42)),
      'RandomForest balanced':pipeline(RandomForestClassifier(n_estimators=60,max_depth=8,min_samples_leaf=8,class_weight='balanced',random_state=42,n_jobs=1),counts,False),
      'XGBoost weighted':pipeline(XGBClassifier(n_estimators=110,max_depth=3,learning_rate=.08,subsample=.9,colsample_bytree=.9,scale_pos_weight=weight,eval_metric='logloss',random_state=42,n_jobs=1,tree_method='hist'),counts,False)
    }
    scoring={'prec':'precision','rec':'recall','f1':'f1','pr_auc':'average_precision','roc_auc':'roc_auc'}
    cvrows=[]
    for name,pipe in approaches.items():
        result=cross_validate(pipe,X,y,cv=CV,scoring=scoring,n_jobs=1,error_score='raise')
        cvrows.append({'approach':name,'precision':result['test_prec'].mean(),'recall':result['test_rec'].mean(),'F1':result['test_f1'].mean(),'PR_AUC':result['test_pr_auc'].mean(),'PR_AUC_fold_sd':result['test_pr_auc'].std(ddof=1),'ROC_AUC':result['test_roc_auc'].mean()})
        print('CV',name,'PR-AUC',round(cvrows[-1]['PR_AUC'],5),flush=True)
    cvdf=pd.DataFrame(cvrows).sort_values('PR_AUC',ascending=False).reset_index(drop=True)
    best=str(cvdf.iloc[0].approach);nextrow=cvdf.iloc[1]
    delta=float(cvdf.iloc[0].PR_AUC-nextrow.PR_AUC)
    near=delta<float(max(cvdf.iloc[0].PR_AUC_fold_sd,nextrow.PR_AUC_fold_sd))
    # For honest PR-AUC tuning, OOF predicts probability for each TRAIN row exactly once.
    winning=approaches[best]
    oof=cross_val_predict(winning,X,y,cv=CV,method='predict_proba',n_jobs=1)[:,1]
    sweep=[]
    for th in np.round(np.arange(.05,.951,.01),2):
        m=metrics(y,oof,th)
        sweep.append({'threshold':float(th),**m})
    sw=pd.DataFrame(sweep)
    ix=int(sw.cost_INR_per_1000.idxmin());selected=float(sw.loc[ix,'threshold'])
    # After all CV/model/threshold selection, fit once on all train, then assess holdout.
    final=clone(winning).fit(X,y)
    ptest=final.predict_proba(Xt)[:,1]
    at05=metrics(yt,ptest,.5);atbest=metrics(yt,ptest,selected)
    joblib.dump(final,MODEL,compress=3)
    assert MODEL.stat().st_size<25_000_000
    save={'chosen_model':best,'threshold':selected,'false_negative_cost_inr':120,'false_positive_cost_inr':15,'selection':'minimum out-of-fold training cost','cv_seed':42,'train_sha256':hashlib.sha256((DATA/'train.csv').read_bytes()).hexdigest()}
    (ROOT/'models'/'cancel_threshold.json').write_text(json.dumps(save,indent=2)+'\n')
    loaded=joblib.load(MODEL)
    assert np.allclose(loaded.predict_proba(Xt.head(5)),final.predict_proba(Xt.head(5)))
    # Decision-tree audit (read-out only, never used to choose the held-out winner).
    dtfull=pipeline(DecisionTreeClassifier(criterion='gini',random_state=42),counts,False).fit(X,y)
    dtprune=pipeline(DecisionTreeClassifier(criterion='gini',max_depth=4,min_samples_leaf=30,random_state=42),counts,False).fit(X,y)
    dt_scores=[]
    for name,d in [('Unpruned',dtfull),('Pruned',dtprune)]:
        dt_scores.append({'model':name,'train_PR_AUC':average_precision_score(y,d.predict_proba(X)[:,1]),'test_PR_AUC':average_precision_score(yt,d.predict_proba(Xt)[:,1])})
    root=dtfull.named_steps['model'].tree_.impurity[0]
    rootcalc=1-(npos/len(y))**2-(nneg/len(y))**2
    assert abs(root-rootcalc)<1e-9
    print('Gini root manual / library:',rootcalc,root)
    pre=dtprune.named_steps['preprocess']
    treerules=export_text(dtprune.named_steps['model'],feature_names=list(pre.get_feature_names_out()),max_depth=4)
    # Separate XGBoost refit for explanations if it isn't selected. TreeExplainer output is raw log-odds margin.
    xgb_model=final if best=='XGBoost weighted' else clone(approaches['XGBoost weighted']).fit(X,y)
    bx=xgb_model.named_steps['features'].transform(Xt)
    transformed=xgb_model.named_steps['preprocess'].transform(bx)
    tree=xgb_model.named_steps['model']
    # SHAP 0.49 cannot parse XGBoost 3.1 vector base_score ('[5E-1]').
    # Compatibility shim changes only metadata decoding, never the fitted trees.
    import shap.explainers._tree as shap_tree
    old_decode=shap_tree.decode_ubjson_buffer
    def normalized_ubjson(fd):
        decoded=old_decode(fd)
        param=decoded['learner']['learner_model_param']
        val=param['base_score']
        if isinstance(val,str) and val.startswith('[') and val.endswith(']'):
            param['base_score']=val[1:-1].split(',')[0]
        return decoded
    shap_tree.decode_ubjson_buffer=normalized_ubjson
    try:
        explain=shap.TreeExplainer(tree,model_output='raw')
    finally:
        shap_tree.decode_ubjson_buffer=old_decode
    shap_all=np.asarray(explain.shap_values(transformed[:min(400,len(Xt))]))
    shapcols=xgb_model.named_steps['preprocess'].get_feature_names_out()
    imp=pd.DataFrame({'feature':shapcols,'mean_abs_SHAP_logodds':np.mean(np.abs(shap_all),axis=0)}).sort_values('mean_abs_SHAP_logodds',ascending=False).head(5)
    all_risk=xgb_model.predict_proba(Xt)[:,1]
    ordered=np.argsort(all_risk)
    chosen=[int(ordered[-1]),int(ordered[len(ordered)//2]),int(ordered[0])]
    sel=transformed[chosen]
    sv=np.asarray(explain.shap_values(sel))
    basevalue=float(np.asarray(explain.expected_value).ravel()[0])
    raw_margin=tree.predict(sel,output_margin=True)
    errors=np.abs(basevalue+sv.sum(axis=1)-raw_margin)
    assert np.all(errors<1e-4),f'SHAP additivity failure: {errors}'
    print('SHAP raw-margin max additivity error',errors.max())
    individual=[]
    for label,idx,row,margin,e in zip(['highest risk','median risk','lowest risk'],chosen,sv,raw_margin,errors):
        top=np.argsort(np.abs(row))[::-1][:3]
        contributions='; '.join(f'{shapcols[j]}: {row[j]:+.6f}' for j in top)
        explanation=('higher' if margin>basevalue else 'lower')
        individual.append({'order_risk_group':label,'order_id':int(u.iloc[idx].order_id),'risk_probability':float(all_risk[idx]),'base_logodds':basevalue,'top_3_signed_SHAP_logodds':contributions,'SHAP_sum_plus_base':float(basevalue+row.sum()),'raw_model_margin':float(margin),'absolute_error':float(e),'operations_interpretation':f'This order has {explanation} cancellation log-odds than the model baseline, driven most by the listed signals; use the fixed cost-tuned threshold for calls.'})
    lines=[
      '# Part B Stage 2: cancellation risk classification',
      '## Business framing / prevalence',
      f'Positive class = `cancelled == 1`. Train: negative **{nneg}**, positive **{npos}** (rate {npos/len(y):.6f}); test: negative **{int((yt==0).sum())}**, positive **{int((yt==1).sum())}** (rate {yt.mean():.6f}). A never-cancelled dummy has held-out accuracy **{1-yt.mean():.6f}**; the no-skill precision-recall AUC benchmark is the positive test share, **{yt.mean():.6f}**.',
      'Accuracy hides missed cancellations because the vast majority finish successfully; even a model that never raises an alert looks successful on accuracy alone. ROC-AUC averages discrimination across false-positive rates without foregrounding positive-class precision, whereas PR-AUC directly summarizes the recall/precision trade-off when cancellation alerts are rare.',
      'Business costs: false negative **INR 120** wasted dispatch; false positive **INR 15** confirmation call. Costs are reported in INR per 1,000 orders.',
      '## Deliberate leakage demonstration and register',
      f'A *diagnostic-only* plain logistic model appended `refund_issued` and `delivery_time_min` to the standard preprocessed features and yielded test ROC-AUC **{leakage_auc:.6f}**. These are post-outcome information and must not be present in an order-time deployment. All subsequent approaches exclude them.',
      '| Excluded raw/derived field | Reason |\n|---|---|\n| `cancelled` | Classification target. |\n| `refund_issued` | Decision after cancellation; serious hindsight leakage. |\n| `delivery_time_min` | Observed only after delivery, unavailable at order placement. |\n| `order_id` | Unique transaction identifier, not a serving predictor. |\n| `customer_id` | High-cardinality ID, not reliably generalizable; not encoded. |\n| `restaurant_id` | Raw ID replaced by train-frozen restaurant frequency and restaurant attributes. |\n| `order_ts` | Raw timestamp replaced by cyclical hour and peak indicators. |\n| `is_value_outlier` | Retrospective audit flag, excluded from serving features. |',
      '**Availability contract:** As in Stage 1, this estimator is for proactive intervention *after restaurant acceptance and rider assignment*, when a live `prep_time_min` estimate and `rider_load` can be known, so both are retained. For a strict pre-dispatch checkout estimate these are not known and must be removed and retrained; do not silently use future measurements. Other predictors represent order details available after checkout. Metadata comes from the local restaurant catalog, frequency counts were frozen from Part A training with no target labels.',
      '## Logistic regression default threshold 0.5',
      'Plain logistic default (max_iter increased for convergence but weight and penalty defaults retained):',md(pd.DataFrame([mb])),
      'Class-weight-balanced logistic:',md(pd.DataFrame([mw])),
      'Confusion-matrix convention: TN, FP, FN, TP. Precision, recall and F1 were independently recomputed from these four cells **and asserted equal to sklearn** for each model.',
      'Five test examples: hard labels versus probabilities:',md(five),
      '## Five-approach stratified fivefold comparison',
      'Identical `StratifiedKFold(n_splits=5,shuffle=True,random_state=42)` splits are used for each pipeline. Fold-specific imputers and encoders fit only on that fold’s training subset. The SMOTE pipeline is `imblearn.pipeline.Pipeline([features,preprocess,SMOTE,model])`; resampling occurs during `fit` only, *after preprocessing*, and never modifies validation or test folds. Logistic one-hot uses `drop="first"`; forests and XGBoost use full dummy encoding.',
      md(cvdf),
      f'Model selected solely by largest training mean PR-AUC: **{best}**, mean **{cvdf.iloc[0].PR_AUC:.6f}**. Runner-up: **{nextrow.approach}**, mean **{nextrow.PR_AUC:.6f}**; difference **{delta:.6f}**. ' +(f'This is a **near tie**, smaller than at least one of the two reported fold standard deviations; choice still follows the stated mean PR-AUC criterion.' if near else 'Difference exceeds the reference fold-standard-deviation comparison; the largest mean is retained.'),
      '## Interpretable tree and pruning',
      md(pd.DataFrame(dt_scores)),
      f'Train-test PR-AUC gap: unpruned **{dt_scores[0]["train_PR_AUC"]-dt_scores[0]["test_PR_AUC"]:.6f}**, pruned **{dt_scores[1]["train_PR_AUC"]-dt_scores[1]["test_PR_AUC"]:.6f}**. Root Gini by hand `1 - p_positive^2 - p_negative^2` = **{rootcalc:.12f}**; library = **{root:.12f}**, assertion < 1e-9 passed.',
      'Text rules, pruned tree (at most depth four):','```text\n'+treerules+'\n```',
      '## Threshold optimization: OOF training only',
      'For each threshold 0.05 through 0.95 inclusive, step 0.01: total cost = `(120*FN + 15*FP) / n * 1000`. To avoid test tuning, all 91 thresholds use fivefold out-of-fold training probabilities from the **selected model**, with each order scored by a fold in which it was absent from fitting.',
      f'Minimum OOF cost threshold **{selected:.2f}**, OOF cost **{sw.loc[ix,"cost_INR_per_1000"]:.6f} INR/1,000**. Training sweep saved in `reports/cancel_threshold_sweep.csv`; chosen threshold saved in `models/cancel_threshold.json`.',
      'Holdout evaluation (the threshold was frozen first):',md(pd.DataFrame([{'threshold':selected,**atbest},{'threshold':0.5,**at05}])),
      '## SHAP TreeExplainer: XGBoost',
      'Explanations are computed with the full-one-hot XGBoost tree from the training data, whether or not that was the highest-CV-PR-AUC selected model. Global top five by mean absolute SHAP are based on the first 400 held-out orders (reporting only):',md(imp),
      'Local SHAP quantity is the **raw log-odds margin**, not the probability. For three held-out examples selected by XGBoost predicted risk (maximum, median, minimum), the assertion `abs(base+sum(shap)-xgboost.predict(...,output_margin=True)) < 1e-4` passed:',
      md(pd.DataFrame(individual)),
      '## Saved artifacts, deployment notes',
      f'`models/cancel_pipeline.joblib` size **{MODEL.stat().st_size:,} bytes**, SHA-256 **`{hashlib.sha256(MODEL.read_bytes()).hexdigest()}`**; build_features is its first pipeline step and `freq_counts` is inside it. Reload and five-row prediction equivalence asserted. **Never deserialize joblib/pickle from an untrusted source.**',
      '## Sources consulted',
      '- imbalanced-learn official Pipeline documentation: https://imbalanced-learn.org/stable/references/generated/imblearn.pipeline.Pipeline.html',
      '- SHAP TreeExplainer reference: https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html',
    ]
    REPORT.write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    sw.to_csv(ROOT/'reports'/'cancel_threshold_sweep.csv',index=False)
    print('FINAL',best,'threshold',selected,'cost',atbest['cost_INR_per_1000'],'PR-AUC test (report-only)',average_precision_score(yt,ptest),'joblib bytes',MODEL.stat().st_size)
if __name__=='__main__':main()

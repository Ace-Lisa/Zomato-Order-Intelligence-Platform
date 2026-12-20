"""Autogenerate audited fairness, privacy, model cards and decision records."""
from pathlib import Path
import json,joblib,sys
import pandas as pd,numpy as np
from sklearn.metrics import precision_score,recall_score,mean_squared_error
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
RD=ROOT/'reports';DOC=ROOT/'docs';D=ROOT/'data'
def md(x):return x.to_markdown(index=False,floatfmt='.6f')
def main():
    train=pd.read_csv(D/'train.csv');test=pd.read_csv(D/'test.csv')
    eta=joblib.load(ROOT/'models'/'eta_pipeline.joblib');risk=joblib.load(ROOT/'models'/'cancel_pipeline.joblib')
    x=test.drop(columns=['cancelled','delivery_time_min']);probs=risk.predict_proba(x)[:,1];pred=(probs>=.55).astype(int)
    test=test.copy();test['risk']=probs;test['selected']=pred;test['eta_pred']=eta.predict(x)
    fairness=[]
    for city,g in test.groupby('city'):
        y=g.cancelled.to_numpy();labels=g.selected.to_numpy()
        tp=int(((y==1)&(labels==1)).sum());fp=int(((y==0)&(labels==1)).sum());pos=int((y==1).sum());neg=int((y==0).sum())
        fairness.append({'city':city,'n':len(g),'positive_orders':pos,'selection_rate':float(labels.mean()),'TPR':tp/pos if pos else 0,'FPR':fp/neg if neg else 0,'precision':tp/(tp+fp) if tp+fp else 0})
    fair=pd.DataFrame(fairness).sort_values('city')
    parity=float(fair.selection_rate.max()-fair.selection_rate.min());eopp=float(fair.TPR.max()-fair.TPR.min());ratio=float(fair.selection_rate.min()/fair.selection_rate.max())
    eta_rmse_bycity=test.groupby('city').apply(lambda g:float(np.sqrt(mean_squared_error(g.delivery_time_min,g.eta_pred))),include_groups=False).reset_index(name='RMSE_min')
    bins=pd.cut(test.distance_km,[-np.inf,3,7,np.inf],labels=['short (<=3)','medium (3-7)','long (>7)']).astype(object).fillna('missing')
    eta_distance=test.assign(distance_band=bins).groupby('distance_band').apply(lambda g:float(np.sqrt(mean_squared_error(g.delivery_time_min,g.eta_pred))),include_groups=False).reset_index(name='RMSE_min')
    # Privacy inventory: every CSV column and every JSON key in the original generator outputs, also train/test.
    csv_names=['orders.csv','restaurants.csv','customers.csv','anomaly_truth.csv','interactions.csv','tickets.csv','train.csv','test.csv']
    priv=[]
    direct={'customer_id','user_id','ticket_id'}
    quasi={'order_id','restaurant_id','order_ts','city','text','question','doc_id','expected_doc_id','late_night_share','monthly_orders'}
    for name in csv_names:
        header=list(pd.read_csv(D/name,nrows=1).columns)
        for c in header:
            kind='direct identifier' if c in direct else ('quasi-identifier' if c in quasi else 'non-identifying')
            decision='do not log; retain only for secured offline joins' if kind=='direct identifier' else ('minimize aggregation and access' if kind=='quasi-identifier' else 'only model-required values, aggregated')
            priv.append({'file':name,'column_or_key':c,'classification':kind,'decision':decision})
    for file in ['help_center.json','golden_set.json']:
        content=json.loads((D/file).read_text())
        for k in list(content[0]):
            kind='quasi-identifier' if k in quasi or k=='question' else 'non-identifying'
            priv.append({'file':file,'column_or_key':k,'classification':kind,'decision':'retain policy identifier/prompt only for evaluation; no request logging'})
    privacy=pd.DataFrame(priv)
    # Three bands derived from Stage 2 action cutoff: low <0.20, mid 0.20-0.55, high >=0.55.
    labels=['no action','confirmation message','human support call']
    levels=pd.cut(probs,[-np.inf,.20,.55,np.inf],right=False,labels=labels)
    oversight=[]
    for name in labels:
        mask=(levels==name)
        count=int(mask.sum());per1000=1000*count/len(test)
        if name=='no action':cost='No incremental contact cost; missed cancellations may cost INR 120 each.'
        elif name=='confirmation message':cost='Assume INR 15 per unnecessary contact as conservative upper bound.'
        else:cost='INR 15 per unnecessary human call; aims to avoid INR 120 missed cancellation.'
        oversight.append({'risk_band':('<0.20' if name=='no action' else '0.20 to <0.55' if name=='confirmation message' else '>=0.55'),'action':name,'test_orders':count,'orders_per_1000':per1000,'cost_implication':cost})
    oversight=pd.DataFrame(oversight)
    metrics=json.loads((RD/'model_metrics.json').read_text())
    (DOC/'model_card_eta.md').write_text('\n\n'.join([
      '# ETA model card: Lasso regression v1',
      '## Intended use\nIn-progress ETA refresh for Indian food-delivery operations only; not a guaranteed promise or initial checkout estimate because prep time and rider load must be available.',
      '## Training data\nDeterministic synthetic Part A cleaned orders: 9,568 train and 2,392 held out. All transformations embedded in the model; raw input order timestamps transformed into cyclical time.',
      f'## Overall test metrics\nBaseline RMSE {metrics["eta_baseline_rmse"]:.6f} min, RMSE {metrics["eta_rmse"]:.6f} min, MAE {metrics["eta_mae"]:.6f} min, R² {metrics["eta_r2"]:.6f}.',
      '## City RMSE\n'+md(eta_rmse_bycity),
      '## Distance RMSE, retaining a separate missing category\n'+md(eta_distance),
      '## Limitations / ethical considerations\nSynthetic patterns lack real disruptions, shift, geographic diversity and uncertainty bands. Large/missing-distance errors should be shown with careful uncertainty communication. Avoid logging raw customer identifiers; monitor location slices without treating protected attributes as causes.'
    ])+'\n')
    (DOC/'model_card_cancel_risk.md').write_text('\n\n'.join([
      '# Cancellation model card: weighted XGBoost v1',
      '## Intended use\nOperations triage after restaurant acceptance/rider assignment. A risk flag is an offer of human assistance, not an automatic cancellation, rejection or penalty.',
      '## Training data\nSynthetic Part A stratified seed-42 split, 9,568 train and 2,392 held out. Excludes refund_issued and delivery_time_min. Production assumes prep_time_min and rider_load available.',
      f'## Test metrics\nPR-AUC {metrics["cancel_pr_auc"]:.6f}; cancelled prevalence {metrics["positive_rate"]:.6f}; threshold 0.55 chose from training out-of-fold cost sweep. Cost: false negative INR 120, false positive INR 15.',
      '## City selection and outcomes at 0.55\n'+md(fair),
      '## Limitations / ethical considerations\nRare cancellations make per-city TPR unstable. Synthetic data and class weighting require calibration checks before deployment. Do not equate payment method correlation with causation; keep final action reviewable and appealable.'
    ])+'\n')
    (DOC/'decisions.md').write_text('''# Engineering decision records and risks

## ADR-001: One feature path
**Context:** Training-serving skew can invalidate offline evaluations. **Decision:** Store `FunctionTransformer(build_features, kw_args={"freq_counts": frozen_train_counts})` as the first step in both serialized pipelines. **Consequence:** Every API call needs only raw permitted fields and the read-only restaurant catalog; tests compare five orders at tolerance 1e-9.

## ADR-002: Human-call threshold 0.55
**Context:** False negatives cost INR 120 and false positive confirmations INR 15. **Decision:** Fix the previously training-OOF chosen 0.55 threshold, not a holdout choice. **Consequence:** Both staffing and disparate impact must be watched after release.

## ADR-003: Stub support service
**Context:** A downloadable local language model and persisted embedding service cannot be guaranteed in the container. **Decision:** Use the Part D policy-text stub with denial when no policy corpus is fitted; no speculative free-form response. **Consequence:** Limited coverage but predictable, attributable answers.

## ADR-004: No request-level personal details in logs
**Context:** Auditability competes with data minimization. **Decision:** Collect only timestamp, endpoint, model version, numeric prediction, confidence and latency. **Consequence:** Aggregate slices must be computed from separately authorized evaluation datasets rather than in live logs.

## Risk register
| Risk | Severity | Control | Owner |
|---|---|---|---|
| Data/label drift | High | Weekly PSI/KS and delayed-label backtesting | ML engineering |
| Miscalibration of rare risk | High | Monthly calibration and human escalation audit | Model risk |
| Privacy leakage | High | No identifiers or raw text in logs; PII output filtering | Privacy lead |
| Missing real-time prep/load | High | Validate availability contract; suppress predictions when absent | Operations |
| Fairness disparity | Medium | Five-city metrics and escalation review | Responsible AI |
| Support retrieval wrong match | Medium | Strict source-only policy stub and refusal threshold | Support |
| Ambiguous model provenance | Medium | Hash artifacts and maintain actual Git history | Engineering |
''')
    return fair,parity,eopp,ratio,privacy,oversight,eta_rmse_bycity,eta_distance
if __name__=='__main__':
    f,p,e,r,priv,over,*_=main()
    print('Fairness',p,e,r,'privacy rows',len(priv));print(f.to_string(index=False));print(over.to_string(index=False))

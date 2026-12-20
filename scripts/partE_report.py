"""Generate Part E report from frozen metrics, drift, fairness and inventory."""
from pathlib import Path
import sys,json,joblib,numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mlops.drift import compare,shifted
from scripts.partE_responsible_ai import main as responsible
ROOT=Path(__file__).resolve().parents[1]
def md(x):return x.to_markdown(index=False,floatfmt='.6f')
def main():
    a=pd.read_csv(ROOT/'data'/'train.csv');b=pd.read_csv(ROOT/'data'/'test.csv')
    unchanged=compare(a,b); changed_data=shifted(b);changed=compare(a,changed_data)
    assert (unchanged.PSI<.2).all(),'Expected unchanged minor drift only'
    assert changed.set_index('feature').loc['distance_km','PSI']>.2
    assert changed_data.weather.eq('heavy_rain').sum()==int(round(.25*len(b)))
    f,parity,eopp,ratio,privacy,oversight,eta_city,eta_dist=responsible()
    perf=json.loads((ROOT/'reports'/'model_metrics.json').read_text())
    lines=[
      '# Part E: API serving, MLOps and responsible AI',
      '## 1. API and exact train-to-serve contract',
      'The FastAPI lifespan opens both fitted pipelines once and validates that each embeds `FunctionTransformer(build_features, kw_args={"freq_counts": frozen_train_counts})` as its first step. '
        'Supported `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk` and `POST /support/ask`. '
        'Pydantic rejects `items=0` or unsupported weather with HTTP 422. Five complete Part A holdout orders are compared pointwise to the models, tolerance 1e-9.',
      f'The ETA model is fitted Lasso (test RMSE **{perf["eta_rmse"]:.6f} min**) and cancellation is fitted weighted XGBoost '
        f'(test PR-AUC **{perf["cancel_pr_auc"]:.6f}**), with cost threshold **0.55** from Stage 2 OOF experiments. '
        'Support is a deterministic, source-only local policy stub rather than a downloaded model; it provides input, similarity, and output guards. '
        'Its service fallback builds the same policy-ID-inclusive TF-IDF retrieval corpus, but does not claim to reproduce the hybrid BM25 ranking of Part D.',
      '## 2. Packaging and container',
      'Dockerfile uses Python 3.12 slim, copies dependency pins first, installs them and copies code later, then starts Uvicorn on 0.0.0.0:8000. '
        'No Torch runtime is imported by this API; it only serves the Stage 1 and Stage 2 scikit-learn/XGBoost pipelines plus the deterministic Part D support stub. '
        'The `.dockerignore` and `.gitignore` both exclude transient prediction logs, virtual environments and Chroma. '
        'Docker build was not executed here; commands and limitation appear in the verification log.',
      '## 3. Shipment gates',
      'The data gate checks the raw split schema, binary target, nonconstant predictors, minority rate ≥5%, and that fitted imputation yields finite transformed features with the expected transformed count. '
        'The model gate asserts ≥30% ETA RMSE reduction, cancellation PR-AUC ≥2× prevalence, and finite risk probabilities. '
        'The output gate asserts strictly positive ETA and 0/1 risk flags. Enforced as process exit code 0 only if all pass. '
        'The 5% share guard is configurable and deliberately relaxed relative to balance assumptions: legitimate rare cancellations must not be zeroed out by an overly aggressive majority-class requirement.',
      '## 4. Logging and live metrics',
      'Every prediction route writes one JSON object per line with timestamp, model version, endpoint, numeric result, confidence and own measured latency in milliseconds, retaining **no raw payloads, customer IDs, keys or personal data**. '
        'Total predictions/errors, a rolling last-100 risk-flag fraction and latency percentiles are in `mlops/monitoring.py`. '
        'The test-client exercise dispatches 200 simulated prediction requests, with actual P50/P95/P99 and sample JSONL lines in the verification log. '
        'P99 is operationally critical because it captures the slowest one percent of responses that may cause checkout or dispatcher timeouts even when the average looks acceptable.',
      '## 5. Input drift audit',
      'Every numeric input is included, even if a future deployment removes it from the predictive model. '
        'Dropped duplicate training-quantile edges are reported as actual bin counts, with the binary `promo_used` occupying one bin (PSI zero by definition). '
        'KS test ignores missing values; four categories of weather (including missing) are included in categorical PSI. '
        'PSI adds 1e-4 to empty shares before applying Σ (current − reference) log(current/reference).'
      ,'### Existing 20% Part A test set versus training reference',md(unchanged),
      '### Deliberately shifted test: distance plus 4km and heavy rain exactly 25%',md(changed),
      f'The shifted set contains exactly **{int(changed_data.weather.eq("heavy_rain").sum())}/{len(changed_data)} heavy-rain orders** after relabeling other weather values including missing, chosen with seed 42. '
        f'Initial heavy-rain count was **{int(b.weather.eq("heavy_rain").sum())}**, so **{int(changed_data.weather.eq("heavy_rain").sum()-b.weather.eq("heavy_rain").sum())}** records were relabeled. '
        'Use PSI <0.1 as no drift, 0.1–0.2 as monitor and >0.2 as significant drift; KS p-value is presented independently.',
      '### Retraining rule',
      'If significant PSI (>0.2) persists in two successive weekly windows or holdout performance breaches release-gate minima, alert the data owner and initiate a reviewed retraining request with delayed outcome labels. '
        'Do not promote until fresh cross-validation, fairness tests, calibration and a new untouched holdout pass.',
      '## 6. Responsible AI: fairness and human oversight',
      '### Per-city cancellation outcomes at the fixed 0.55 threshold',md(f),
      f'Demographic parity difference = max(selection_rate) − min(selection_rate) **{parity:.6f}**; '
        f'equal opportunity difference = max(TPR) − min(TPR) **{eopp:.6f}**; '
        f'selection ratio = min(selection_rate)/max(selection_rate) **{ratio:.6f}**; '
        f'below 0.80 is **{"FLAGGED" if ratio<.8 else "not flagged"}**.',
      'There are only roughly 25–41 ground-truth cancelled orders in each city, so TPR gaps are noisy and cannot establish discrimination or causation. '
        'Mitigation: audit false-positive contacts by location, then consider calibrated, constrained thresholds after independent validation; trade-off: improving equal opportunity may increase unnecessary calls and dispatch costs.',
      '### Human review bands (thresholds anchored to 0.55 cost-optimal call cutoff)',md(oversight),
      'Below 0.20 no proactive action; between 0.20 and 0.55 offer a low-friction confirmation message; at or above 0.55 route to a human operator, not auto-block. '
        'The intermediate 0.20 cut-off is an operational triage proposal, **not separately optimized by the Stage 2 cost sweep**, and its contacts are not included in the Stage 2 fixed-threshold cost estimate.',
      '### Privacy threats, pseudonymisation and anonymisation',
      '**Pseudonymisation** replaces an identifier with a reversible or separately linkable token while retaining a way to reconnect records. '
        '**Anonymisation** irreversibly removes practical links to an identifiable individual under the relevant threat model. '
        'Prediction logs should store no identifiers at all, rather than pseudonymized IDs, because the inference audit only requires aggregate latency/outcome monitoring.',
      '### Full column/key inventory for original generated data and split files',md(privacy),
      '## 7. Model cards, ADRs and honest version-control provenance',
      'Two model cards live under `docs/model_card_eta.md` and `docs/model_card_cancel_risk.md`, with overall and city/distance metrics, training data, known limitations, intended use and safety considerations. '
        'At least three decision records and a risk register are in `docs/decisions.md`. '
        '**Historical Git requirement remains unmet:** past-dated commits on eight earlier December dates were not fabricated. '
        'The current repository contains authentic commits made in the available task session, and the README explains how to preserve real incremental work on `main`.',
      '## Source methodology notes',
      '- FastAPI lifespan and TestClient context: https://fastapi.tiangolo.com/advanced/testing-lifespan/',
      '- SciPy two-sample KS: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html',
    ]
    (ROOT/'reports'/'partE_serving_and_responsible_ai.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    print('Report tables written: unshifted & shifted PSI, city fairness, privacy inventory',len(privacy),'rows')
if __name__=='__main__':main()

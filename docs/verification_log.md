# Part E verification log (actually executed local checks)

## FastAPI TestClient acceptance run

Command: `PYTHONPATH=. python tests/api_checks.py` (run from project root). Exit status: **0**.

```text
/ 200 OK
/health 200 {'status': 'ok'}
/info 200 OK
order_id 100376 ETA difference 0.0 risk difference 0.0
order_id 105045 ETA difference 0.0 risk difference 0.0
order_id 105272 ETA difference 0.0 risk difference 0.0
order_id 104708 ETA difference 0.0 risk difference 0.0
order_id 101619 ETA difference 0.0 risk difference 0.0
invalid items=0: 422
policy asked: 200 sources= ['ZPOL-GC-04']
injection: 200 refused= True
200-request metrics: {
  "total_predictions": 210,
  "total_errors": 1,
  "flag_share_last_100": 0.4,
  "P50_ms": 13.129092000099263,
  "P95_ms": 51.759831000083516,
  "P99_ms": 53.38919334005823
}
Structured log schema verified, total lines 210
```

Five held-out valid orders had absolute API-versus-offline ETA and cancellation differences equal to zero, satisfying tolerance **<1e-9**. The invalid body was HTTP **422**; injection attempt refused.

All 200 simulated prediction requests returned 200. P50/P95/P99 timings are measured for the internal prediction work, not whole HTTP roundtrips. P99 is important because rare slow responses cause poor tail-user experience even when the typical request is fast.

## Shipment gate: passing run

Command: `PYTHONPATH=. python mlops/pipeline_gates.py` (exit **0**).

```text
data_quality: PASS; binary targets, no constant features, minority>=5%, imputation and feature counts verified
model: PASS; ETA improvement>=30%, PR-AUC>=2x prevalence, all probabilities finite
output: PASS; ETA strictly positive; binary risk labels
```

## Shipment gate: deliberately failing run

Command: `PYTHONPATH=. python mlops/pipeline_gates.py --constant-feature items` (exit **1**). This modifies a copy of the training frame, not the committed `train.csv`.

```text
data_quality: FAIL; constant feature: items
model: PASS; ETA improvement>=30%, PR-AUC>=2x prevalence, all probabilities finite
output: PASS; ETA strictly positive; binary risk labels
```

## Prediction JSONL samples: first 20 lines

All JSON keys are allowlisted: timestamp, model_version, endpoint, prediction, confidence, latency_ms. These lines contain names of structured fields, but never the raw order, identity, secrets or request data.

```json
{"timestamp": "2026-12-20T04:13:50.510132+00:00", "model_version": "eta-v1", "endpoint": "/predict/eta", "prediction": 49.567874723433725, "confidence": 0.019775400992610603, "latency_ms": 17.4673}
{"timestamp": "2026-12-20T04:13:50.532381+00:00", "model_version": "risk-v1", "endpoint": "/predict/cancel-risk", "prediction": 0.1704629510641098, "confidence": 0.8295370489358902, "latency_ms": 13.9671}
{"timestamp": "2026-12-20T04:13:50.617997+00:00", "model_version": "eta-v1", "endpoint": "/predict/eta", "prediction": 57.09112496497619, "confidence": 0.01721433352517982, "latency_ms": 13.4983}
{"timestamp": "2026-12-20T04:13:50.677485+00:00", "model_version": "risk-v1", "endpoint": "/predict/cancel-risk", "prediction": 0.7953518033027649, "confidence": 0.7953518033027649, "latency_ms": 53.3474}
{"timestamp": "2026-12-20T04:13:50.725663+00:00", "model_version": "eta-v1", "endpoint": "/predict/eta", "prediction": 58.72544950374796, "confidence": 0.016743281269691355, "latency_ms": 13.9588}
{"timestamp": "2026-12-20T04:13:50.785622+00:00", "model_version": "risk-v1", "endpoint": "/predict/cancel-risk", "prediction": 0.13639380037784576, "confidence": 0.8636061996221542, "latency_ms": 50.8556}
{"timestamp": "2026-12-20T04:13:50.834005+00:00", "model_version": "eta-v1", "endpoint": "/predict/eta", "prediction": 35.25052970898818, "confidence": 0.027585803794531967, "latency_ms": 12.5784}
{"timestamp": "2026-12-20T04:13:50.891018+00:00", "model_version": "risk-v1", "endpoint": "/predict/cancel-risk", "prediction": 0.03876398503780365, "confidence": 0.9612360149621964, "latency_ms": 12.9617}
{"timestamp": "2026-12-20T04:13:50.935834+00:00", "model_version": "eta-v1", "endpoint": "/predict/eta", "prediction": 58.457148513041425, "confidence": 0.01681883549764682, "latency_ms": 12.4664}
{"timestamp": "2026-12-20T04:13:50.994701+00:00", "model_version": "risk-v1", "endpoint": "/predict/cancel-risk", "prediction": 0.9202600121498108, "confidence": 0.9202600121498108, "latency_ms": 14.6226}
{"timestamp": "2026-12-20T04:13:51.086865+00:00", "model_version": "eta-v1", "endpoint": "/predict/eta", "prediction": 49.567874723433725, "confidence": 0.019775400992610603, "latency_ms": 51.5502}
{"timestamp": "2026-12-20T04:13:51.106241+00:00", "model_version": "risk-v1", "endpoint": "/predict/cancel-risk", "prediction": 0.1704629510641098, "confidence": 0.8295370489358902, "latency_ms": 13.7155}
{"timestamp": "2026-12-20T04:13:51.125259+00:00", "model_version": "eta-v1", "endpoint": "/predict/eta", "prediction": 57.09112496497619, "confidence": 0.01721433352517982, "latency_ms": 12.3961}
{"timestamp": "2026-12-20T04:13:51.183944+00:00", "model_version": "risk-v1", "endpoint": "/predict/cancel-risk", "prediction": 0.7953518033027649, "confidence": 0.7953518033027649, "latency_ms": 52.6271}
{"timestamp": "2026-12-20T04:13:51.202937+00:00", "model_version": "eta-v1", "endpoint": "/predict/eta", "prediction": 58.72544950374796, "confidence": 0.016743281269691355, "latency_ms": 12.8676}
{"timestamp": "2026-12-20T04:13:51.221506+00:00", "model_version": "risk-v1", "endpoint": "/predict/cancel-risk", "prediction": 0.13639380037784576, "confidence": 0.8636061996221542, "latency_ms": 12.5829}
{"timestamp": "2026-12-20T04:13:51.276912+00:00", "model_version": "eta-v1", "endpoint": "/predict/eta", "prediction": 35.25052970898818, "confidence": 0.027585803794531967, "latency_ms": 12.131}
{"timestamp": "2026-12-20T04:13:51.295754+00:00", "model_version": "risk-v1", "endpoint": "/predict/cancel-risk", "prediction": 0.03876398503780365, "confidence": 0.9612360149621964, "latency_ms": 13.0497}
{"timestamp": "2026-12-20T04:13:51.315649+00:00", "model_version": "eta-v1", "endpoint": "/predict/eta", "prediction": 58.457148513041425, "confidence": 0.01681883549764682, "latency_ms": 13.2328}
{"timestamp": "2026-12-20T04:13:51.333693+00:00", "model_version": "risk-v1", "endpoint": "/predict/cancel-risk", "prediction": 0.9202600121498108, "confidence": 0.9202600121498108, "latency_ms": 12.4627}
```

## Docker build and service status

Command to build: `docker build -t order-intelligence:part-e .`

Command to run: `docker run --rm -p 8000:8000 order-intelligence:part-e`

Health probe command: `curl -s http://127.0.0.1:8000/health` (expected `{"status":"ok"}`).

**Docker unavailable in the execution environment:** `command -v docker` returned no executable. The image was not built, no container was started and the container health probe was **not executed**. Actual local TestClient `/health` returned `{"status":"ok"}` (see above), which is not a substitute claim for Docker verification.

## Git history provenance

The `main` branch has **12 authentic, meaningful commits** (messages of at least five words) made during this implementation session, but all on **one actual calendar day** rather than the requested eight. The eight-day historical requirement is **not met**; this was not disguised by rewriting commit dates. The `.git` history is included in the ZIP for inspection.

```text
b1ae77b 2026-12-20 Document reproducible verification and ethical decisions
c5be53e 2026-12-20 Verify API parity and responsible evaluations
817ce66 2026-12-20 Implement shipment gates and drift inspection
b83d4d7 2026-12-20 Expose versioned FastAPI predictions with monitoring
22244d3 2026-12-20 Enforce policy grounded assistance and guards
d791ac3 2026-12-20 Record fitted pipelines and risk threshold
51827e1 2026-12-20 Implement saved regression and classification training
68751c8 2026-12-20 Share validated feature engineering across serving
1055b68 2026-12-20 Commit cleaned split and supporting generated datasets
01332b8 2026-12-20 Reconstruct fixed holdout and cleaning protocol
8791899 2026-12-20 Preserve deterministic synthetic source generator implementation
0b3961f 2026-12-20 Add reproducible dependency and container configuration
```

## Running environment note

Local Python 3.12, Linux CPU. A SciPy warning indicated that NumPy 2.5.5 was above SciPy 1.13.1’s declared compatibility range; the tests nevertheless passed. `requirements.txt` instead selects a compatible pinned **NumPy 1.26.4** target for fresh reproductions, which has not been separately installed and reverified here.

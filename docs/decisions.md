# Engineering decision records and risks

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

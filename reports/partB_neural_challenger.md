# Part B Stage 3: PyTorch cancellation challenger (tasks 17-21)

## Shared dataset, feature encoding and evaluation isolation

Part A `data/train.csv`: 9568 orders (positives 626); `data/test.csv`: 2392 orders (positives 157). Positive class: `cancelled=1`. The same fitted *full-one-hot* Stage 2 XGBoost preprocessing transform is reused to produce dense float32 matrices; its imputation, standardization, categories and frozen restaurant-frequency counts come exclusively from Part A training rows, not test. A stratified seed-42 80/20 split of the Part A training partition is used for MLP gradient updates and validation. One subtlety: since the Stage 2 preprocessing was fitted once on the whole training set, unsupervised preprocessing also saw features from the MLP validation subsection (but no validation target labels); this follows the requirement to reuse the same Stage 2 fitted transform exactly.

## Model and parameter counts

Input **36** -> Dense(64) -> BatchNorm1d(64) -> ReLU -> Dense(32) -> BatchNorm1d(32) -> ReLU -> Dense(1 raw logit). No output batch normalization, ReLU or separately trained sigmoid. All linear weights He (Kaiming) initialized.

By formula: `(36*64+64) + (64*32+32) + (32*1+1) + 2*64 + 2*32` = **4673** trainable parameters. By PyTorch `sum(p.numel() for p in model.parameters())` = **4673**, assertion passed.

## Training protocol and epoch journal

CPU-only, deterministic seed 42; Adam initial rate 0.002, generated minibatches with batch size 256 and shuffle=True. Combined sigmoid/BCE logit loss `nn.BCEWithLogitsLoss(pos_weight=14.277445)`, where the class weight uses only the 80% neural fitting subset. Stages per batch: `zero_grad`, forward, loss, backward, optimizer step. Validation uses `model.eval()` and `@torch.no_grad()`.

`ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` tracks validation PR-AUC. Early stopping patience=8, max epochs=60. **Early stopping triggered after epoch 14: 8 epochs without validation PR-AUC improvement (best epoch 6)**; best epoch **6**, best validation PR-AUC **0.313183**.

|   epoch |   train_loss |   val_PR_AUC |   learning_rate | best_saved   |   epochs_without_improvement |
|--------:|-------------:|-------------:|----------------:|:-------------|-----------------------------:|
|       1 |     1.239148 |     0.238327 |        0.002000 | yes          |                            0 |
|       2 |     1.100439 |     0.282489 |        0.002000 | yes          |                            0 |
|       3 |     1.043983 |     0.304308 |        0.002000 | yes          |                            0 |
|       4 |     1.006097 |     0.312117 |        0.002000 | yes          |                            0 |
|       5 |     0.968739 |     0.309907 |        0.002000 | no           |                            1 |
|       6 |     0.934883 |     0.313183 |        0.002000 | yes          |                            0 |
|       7 |     0.913139 |     0.306121 |        0.002000 | no           |                            1 |
|       8 |     0.882393 |     0.302975 |        0.002000 | no           |                            2 |
|       9 |     0.855683 |     0.282982 |        0.002000 | no           |                            3 |
|      10 |     0.832583 |     0.287855 |        0.001000 | no           |                            4 |
|      11 |     0.804092 |     0.285738 |        0.001000 | no           |                            5 |
|      12 |     0.786165 |     0.283133 |        0.001000 | no           |                            6 |
|      13 |     0.771384 |     0.278799 |        0.001000 | no           |                            7 |
|      14 |     0.757183 |     0.275495 |        0.000500 | no           |                            8 |

## Checkpoint and leakage checks

Best `state_dict` saved to `models/cancel_mlp.pt` (size 24,866 bytes, SHA-256 `43e239e0c9097e1714192296606821aef415a2a244450e1fe03dc70bc45f7f87`). Weights reloaded into two separately constructed model instances; their validation logits agree within 1e-6 (asserted). No evaluation on the test set occurred until epochs were chosen and model/threshold frozen.

## Fixed-threshold holdout comparison

Stage 2 weighted XGBoost uses its **pre-existing training-OOF** cost threshold **0.58** from `models/cancel_threshold.json`. MLP threshold **0.57** minimizes `(120*FN+15*FP)/n*1000` on the Stage 3 validation subset only (validation cost INR 5297.805643/1,000). The holdout is used exclusively here for reporting. PR-AUC is sklearn average precision from probabilities, not 0/1 labels.

| model               |   threshold |   PR_AUC |   recall |   precision |   cost_INR_per_1000 |   TN |   FP |   FN |   TP |
|:--------------------|------------:|---------:|---------:|------------:|--------------------:|-----:|-----:|-----:|-----:|
| Stage 2 XGBoost     |    0.580000 | 0.329925 | 0.598726 |    0.216590 |         5292.642140 | 1895 |  340 |   63 |   94 |
| Stage 3 PyTorch MLP |    0.570000 | 0.305282 | 0.611465 |    0.184971 |         5712.792642 | 1812 |  423 |   61 |   96 |

## Deployment recommendation (150-word maximum)

Serve Stage 2 XGBoost. XGBoost achieves PR-AUC 0.330 and operating cost INR 5293 per 1,000 orders at its training-selected threshold 0.58; the MLP achieves PR-AUC 0.305 and cost INR 5713 at its validation-selected threshold 0.57. XGBoost benefits from directly interpretable SHAP feature contributions and simpler tabular deployment; the MLP requires a separately versioned scaler, architecture and weights. Prefer the challenger only if it materially improves both ranking quality and false-positive/false-negative operating cost; otherwise retain the established tree and monitor both on future orders.

## Reproducibility and provenance

Training CSV SHA-256: `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`. Neural architecture in `src/neural.py`, shared preprocessing in `src/features.py`, run script in `scripts/partB_neural_challenger.py`. Do not load untrusted joblib or torch pickle files. Use `weights_only=True` for checkpoint loading.

## References

- PyTorch library definition of positive-class weighting: https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html

- PyTorch BatchNorm1d: https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html

- scikit-learn average precision: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html

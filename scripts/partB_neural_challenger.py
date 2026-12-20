"""Stage 3: 80/20 stratified training validation, PyTorch CPU MLP, frozen test evaluation.
"""
from pathlib import Path
import sys,os,json,hashlib,copy,random
import numpy as np,pandas as pd,joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score,precision_score,recall_score,confusion_matrix
from xgboost import XGBClassifier
import torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.features import pipeline
from src.neural import CancelMLP,parameter_count
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data';MODELS=ROOT/'models';REPORT=ROOT/'reports'/'partB_neural_challenger.md'
BATCH=256;PATIENCE=8;MAX_EPOCHS=60;SEED=42
FN_COST=120;FP_COST=15

def table(frame):return frame.to_markdown(index=False,floatfmt='.6f')
def performance(y,probs,threshold):
    yhat=(np.asarray(probs)>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,yhat,labels=[0,1]).ravel()
    return {'PR_AUC':float(average_precision_score(y,probs)),
            'recall':float(recall_score(y,yhat,zero_division=0)),
            'precision':float(precision_score(y,yhat,zero_division=0)),
            'cost_INR_per_1000':float((120*fn+15*fp)/len(y)*1000),
            'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp)}

def best_cost_threshold(y,probs):
    grid=np.round(np.arange(.05,.951,.01),2)
    vals=[performance(y,probs,float(th))['cost_INR_per_1000'] for th in grid]
    return float(grid[int(np.argmin(vals))]),float(min(vals))

@torch.no_grad()
def logits(model,x):
    model.eval()
    return model(torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32))).view(-1).cpu().numpy()

def main():
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    # CPU is selected explicitly for reproducibility, regardless of CUDA availability.
    tr=pd.read_csv(DATA/'train.csv');te=pd.read_csv(DATA/'test.csv')
    assert len(tr)==9568 and len(te)==2392
    y=tr.cancelled.astype(int).to_numpy(); yt=te.cancelled.astype(int).to_numpy()
    freq={int(k):int(v) for k,v in tr.restaurant_id.value_counts().to_dict().items()}
    xtr=tr.drop(columns=['cancelled']);xte=te.drop(columns=['cancelled'])
    # Load the Stage 2 model and reuse the SAME already-fitted preprocessing objects.
    # No refitting the preprocessing (or classifier) on MLP validation or test rows.
    tree=joblib.load(MODELS/'cancel_pipeline.joblib')
    assert list(tree.named_steps)==['features','preprocess','model']
    assert tree.named_steps['features'].kw_args['freq_counts']==freq
    assert isinstance(tree.named_steps['model'],XGBClassifier)
    dataset_hash=hashlib.sha256((DATA/'train.csv').read_bytes()).hexdigest()
    stage2_meta=MODELS/'cancel_threshold.json'
    assert stage2_meta.exists(), 'Stage 2 fixed training-selected threshold file is required.'
    stage2_cfg=json.loads(stage2_meta.read_text())
    assert stage2_cfg['chosen_model']=='XGBoost weighted'
    assert stage2_cfg['train_sha256']==dataset_hash
    tree_threshold=float(stage2_cfg['threshold'])
    assert .05<=tree_threshold<=.95
    # Reuse the EXACT fitted preprocessing from the Stage 2 tree's pipeline.
    tr_features=tree.named_steps['features'].transform(xtr)
    te_features=tree.named_steps['features'].transform(xte)
    transform=tree.named_steps['preprocess']
    alltr=transform.transform(tr_features)
    alltest=transform.transform(te_features)
    if hasattr(alltr,'toarray'):alltr=alltr.toarray()
    if hasattr(alltest,'toarray'):alltest=alltest.toarray()
    alltr=np.asarray(alltr,dtype=np.float32)
    alltest=np.asarray(alltest,dtype=np.float32)
    assert np.isfinite(alltr).all() and np.isfinite(alltest).all()
    ix_train,ix_val=train_test_split(np.arange(len(y)),test_size=0.2,random_state=42,stratify=y)
    tx,ty=alltr[ix_train],y[ix_train]; vx,vy=alltr[ix_val],y[ix_val]
    net=CancelMLP(alltr.shape[1]).to('cpu')
    n_params=parameter_count(alltr.shape[1],net)
    pos_weight=float((ty==0).sum()/(ty==1).sum())
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight],dtype=torch.float32))
    optimizer=torch.optim.Adam(net.parameters(),lr=.002,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=3,min_lr=1e-5)
    tensor_data=TensorDataset(torch.tensor(tx,dtype=torch.float32),torch.tensor(ty.reshape(-1,1),dtype=torch.float32))
    rng=torch.Generator().manual_seed(SEED)
    loader=DataLoader(tensor_data,batch_size=BATCH,shuffle=True,generator=rng,num_workers=0)
    last_best=-np.inf;bad=0;best_epoch=0;hist=[];checkpoint=MODELS/'cancel_mlp.pt';stopped='Reached maximum 60 epochs'
    for epoch in range(1,MAX_EPOCHS+1):
        net.train();total=0; seen=0
        for xb,yb in loader:
            # Required five stages, in this exact order.
            optimizer.zero_grad(set_to_none=True)
            outputs=net(xb)
            loss=loss_fn(outputs,yb)
            loss.backward()
            optimizer.step()
            total+=loss.item()*len(xb);seen+=len(xb)
        train_loss=total/seen
        logits_val=logits(net,vx)  # decorated with @torch.no_grad(), model.eval()
        probs_val=torch.sigmoid(torch.tensor(logits_val)).numpy()
        val_ap=float(average_precision_score(vy,probs_val))
        scheduler.step(val_ap)
        lr=float(optimizer.param_groups[0]['lr'])
        improves=val_ap>last_best+1e-6
        if improves:
            last_best=val_ap;best_epoch=epoch;bad=0
            # Save the EXACT best parameters, including batch-norm running buffers.
            torch.save(net.state_dict(),checkpoint)
        else:
            bad+=1
        hist.append({'epoch':epoch,'train_loss':train_loss,'val_PR_AUC':val_ap,'learning_rate':lr,'best_saved':'yes' if improves else 'no','epochs_without_improvement':bad})
        print(f'Epoch {epoch:02d}: loss={train_loss:.5f}; val PR-AUC={val_ap:.5f}; lr={lr:.7f}; bad={bad}',flush=True)
        if bad>=PATIENCE:
            stopped=f'Early stopping triggered after epoch {epoch}: 8 epochs without validation PR-AUC improvement (best epoch {best_epoch})'
            break
    # Reload into a FRESH instance; no test-set access used for weight decisions.
    saved_net=CancelMLP(alltr.shape[1]).to('cpu')
    weights=torch.load(checkpoint,map_location='cpu',weights_only=True)
    saved_net.load_state_dict(weights)
    best_saved_logits=logits(saved_net,vx)
    shadow=CancelMLP(alltr.shape[1]).to('cpu');shadow.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    assert np.max(np.abs(logits(shadow,vx)-best_saved_logits))<1e-6
    print('Fresh checkpoint reload logits assertion passed (<1e-6).')
    # Challenger threshold on validation probabilities ONLY (no test threshold tuning).
    val_probs=torch.sigmoid(torch.tensor(best_saved_logits)).numpy()
    mlp_threshold,val_cost=best_cost_threshold(vy,val_probs)
    # Final test evaluations start here. Tree rule fixed from Stage 2 training OOF.
    test_mlp_probs=torch.sigmoid(torch.tensor(logits(saved_net,alltest))).numpy()
    test_tree_probs=tree.predict_proba(xte)[:,1]
    mlp_result=performance(yt,test_mlp_probs,mlp_threshold)
    tree_result=performance(yt,test_tree_probs,tree_threshold)
    comparison=pd.DataFrame([{'model':'Stage 2 XGBoost','threshold':tree_threshold,**tree_result},
                             {'model':'Stage 3 PyTorch MLP','threshold':mlp_threshold,**mlp_result}])
    cost_win=mlp_result['cost_INR_per_1000']<tree_result['cost_INR_per_1000']
    pr_win=mlp_result['PR_AUC']>tree_result['PR_AUC']
    winner='PyTorch MLP' if cost_win and pr_win else 'Stage 2 XGBoost'
    recommendation=(f'Serve {winner}. XGBoost achieves PR-AUC {tree_result["PR_AUC"]:.3f} and operating cost '
      f'INR {tree_result["cost_INR_per_1000"]:.0f} per 1,000 orders at its training-selected threshold {tree_threshold:.2f}; '
      f'the MLP achieves PR-AUC {mlp_result["PR_AUC"]:.3f} and cost INR {mlp_result["cost_INR_per_1000"]:.0f} '
      f'at its validation-selected threshold {mlp_threshold:.2f}. '
      'XGBoost benefits from directly interpretable SHAP feature contributions and simpler tabular deployment; '
      'the MLP requires a separately versioned scaler, architecture and weights. '
      'Prefer the challenger only if it materially improves both ranking quality and false-positive/false-negative operating cost; '
      'otherwise retain the established tree and monitor both on future orders.')
    assert len(recommendation.split())<=150
    report=[
      '# Part B Stage 3: PyTorch cancellation challenger (tasks 17-21)',
      '## Shared dataset, feature encoding and evaluation isolation',
      f'Part A `data/train.csv`: {len(tr)} orders (positives {y.sum()}); `data/test.csv`: {len(te)} orders '
        f'(positives {yt.sum()}). Positive class: `cancelled=1`. '
        'The same fitted *full-one-hot* Stage 2 XGBoost preprocessing transform is reused to produce dense float32 matrices; '
        'its imputation, standardization, categories and frozen restaurant-frequency counts come exclusively from Part A training rows, not test. '
        'A stratified seed-42 80/20 split of the Part A training partition is used for MLP gradient updates and validation. '
        'One subtlety: since the Stage 2 preprocessing was fitted once on the whole training set, unsupervised preprocessing '
        'also saw features from the MLP validation subsection (but no validation target labels); this follows the requirement '
        'to reuse the same Stage 2 fitted transform exactly.',
      '## Model and parameter counts',
      f'Input **{alltr.shape[1]}** -> Dense(64) -> BatchNorm1d(64) -> ReLU -> Dense(32) -> BatchNorm1d(32) -> ReLU -> Dense(1 raw logit). '
        'No output batch normalization, ReLU or separately trained sigmoid. All linear weights He (Kaiming) initialized.',
      f'By formula: `({alltr.shape[1]}*64+64) + (64*32+32) + (32*1+1) + 2*64 + 2*32` '
        f'= **{n_params}** trainable parameters. By PyTorch `sum(p.numel() for p in model.parameters())` = **{n_params}**, assertion passed.',
      '## Training protocol and epoch journal',
      f'CPU-only, deterministic seed {SEED}; Adam initial rate 0.002, generated minibatches with batch size 256 and shuffle=True. '
        f'Combined sigmoid/BCE logit loss `nn.BCEWithLogitsLoss(pos_weight={pos_weight:.6f})`, where the class weight '
        'uses only the 80% neural fitting subset. Stages per batch: `zero_grad`, forward, loss, backward, optimizer step. '
        'Validation uses `model.eval()` and `@torch.no_grad()`.',
      f'`ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` tracks validation PR-AUC. '
        f'Early stopping patience=8, max epochs=60. **{stopped}**; best epoch **{best_epoch}**, '
        f'best validation PR-AUC **{last_best:.6f}**.',
      table(pd.DataFrame(hist)),
      '## Checkpoint and leakage checks',
      f'Best `state_dict` saved to `models/cancel_mlp.pt` (size {checkpoint.stat().st_size:,} bytes, '
        f'SHA-256 `{hashlib.sha256(checkpoint.read_bytes()).hexdigest()}`). '
        'Weights reloaded into two separately constructed model instances; their validation logits agree within 1e-6 (asserted). '
        'No evaluation on the test set occurred until epochs were chosen and model/threshold frozen.',
      '## Fixed-threshold holdout comparison',
      f'Stage 2 weighted XGBoost uses its **pre-existing training-OOF** cost threshold **{tree_threshold:.2f}** '
        f'from `models/cancel_threshold.json`. MLP threshold **{mlp_threshold:.2f}** minimizes '
        f'`(120*FN+15*FP)/n*1000` on the Stage 3 validation subset only '
        f'(validation cost INR {val_cost:.6f}/1,000). The holdout is used exclusively here for reporting. '
        'PR-AUC is sklearn average precision from probabilities, not 0/1 labels.',
      table(comparison),
      '## Deployment recommendation (150-word maximum)',recommendation,
      '## Reproducibility and provenance',
      f'Training CSV SHA-256: `{dataset_hash}`. Neural architecture in `src/neural.py`, shared preprocessing in '
        '`src/features.py`, run script in `scripts/partB_neural_challenger.py`. '
        'Do not load untrusted joblib or torch pickle files. Use `weights_only=True` for checkpoint loading.',
      '## References',
      '- PyTorch library definition of positive-class weighting: https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html',
      '- PyTorch BatchNorm1d: https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html',
      '- scikit-learn average precision: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html',
    ]
    REPORT.write_text('\n\n'.join(report)+'\n',encoding='utf-8')
    print('Stage 3 completed:',winner,'MLP PR AUC',mlp_result['PR_AUC'],'tree PR AUC',tree_result['PR_AUC'])
if __name__=='__main__':main()

"""Band power + RBF SVM. Ordered inner validation, untouched outer test.
Same feature extraction as original script; validation-only selection of C.
One deterministic fit per outer fold (not pseudo-repeated).
Requires dataloader_5folds_validation.py and training_utils_validation.py.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import scipy, sklearn, joblib
from scipy.signal import welch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix
from dataloader_5folds_validation import split_fold, make_loader
from training_utils_validation import atomic, write_json, write_csv, sha

def extract_bandpower(x, sfreq=50., channels=19, seq_len=100):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (seq_len, channels):
        raise ValueError(f'Expected [B,{seq_len},{channels}], got {x.shape}')
    if not np.isfinite(x).all():
        raise ValueError('Non-finite EEG input')
    if sfreq <= 26:
        raise ValueError('Sampling frequency must exceed 26 Hz for beta band')
    # Whole segment gives 0.5 Hz bin spacing for 2 s of data.
    f, psd = welch(x, fs=sfreq, window='hann', nperseg=seq_len,
                   noverlap=0, detrend='constant', scaling='density', axis=1)
    df = f[1] - f[0]
    bands = [(1,4), (4,8), (8,13), (13,min(30,sfreq/2))]
    powers = []
    for lo, hi in bands:
        mask = (f >= lo) & (f < hi)
        if not mask.any():
            raise ValueError(f'No spectral bins for {lo}-{hi} Hz')
        powers.append(psd[:, mask, :].sum(axis=1)*df)
    p = np.stack(powers, axis=-1)  # B,C,4
    # Scale-adaptive numerical floor; avoids imposing a microvolt/volt unit.
    total = p.sum(axis=-1, keepdims=True)
    eps = np.maximum(total * 1e-12, np.finfo(np.float64).tiny)
    absolute = np.log10(np.maximum(p, eps))
    relative = p / np.maximum(total, eps)
    return np.concatenate([absolute, relative], axis=-1).reshape(len(x), -1)


def collect(loader, args):
    features, labels = [], []
    for x, y in loader:
        features.append(extract_bandpower(x.detach().cpu().numpy(), args.sfreq,
                                          args.channels, args.seq_len))
        labels.append(y.detach().cpu().numpy().reshape(-1))
    X, y = np.concatenate(features), np.concatenate(labels)
    if len(X) != len(y) or not np.isin(y, [0,1]).all():
        raise ValueError('Expected one binary label per EEG segment')
    if len(np.unique(y)) != 2:
        raise ValueError('Both classes must be represented in each partition')
    return X, y.astype(np.int64)


def metrics(y, pred):
    return dict(accuracy=accuracy_score(y,pred),
                macro_f1=f1_score(y,pred,labels=[0,1],average='macro',zero_division=0),
                balanced_accuracy=balanced_accuracy_score(y,pred))


def summarise(root, folds):
    rows=[json.loads(p.read_text()) for p in sorted(root.glob('fold_*/completed.json'))]
    write_csv(root/'fold_results.csv',rows)
    summary=dict(completed_runs=len(rows),expected_runs=len(folds),complete=len(rows)==len(folds))
    for k in ('accuracy','macro_f1','balanced_accuracy'):
        v=np.array([r[k] for r in rows]); summary[k+'_mean']=float(v.mean()); summary[k+'_sd']=float(v.std(ddof=0))
    # Alias main-trainer metric names for direct table assembly.
    for long,short in (('accuracy','acc'),('balanced_accuracy','bacc')):
        for suffix in ('_mean','_sd'):summary[short+suffix]=summary[long+suffix]
    write_json(root/'summary.json',summary); write_csv(root/'summary.csv',[summary])
    print(root, summary,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mat-file',default='Data/spilit_full_loop.mat')
    p.add_argument('--output-dir',default='results/bandpower_svm_validation')
    p.add_argument('--interval',default='unspecified')
    p.add_argument('--car-drone-ind',nargs='+',type=int,choices=[1,2],default=[1,2])
    p.add_argument('--folds',nargs='+',type=int,choices=range(1,6),default=list(range(1,6)))
    p.add_argument('--sfreq',type=float,choices=[50,100],default=50)
    p.add_argument('--channels',type=int,default=19)
    p.add_argument('--seq-len',type=int,default=100)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--val-fraction',type=float,default=.2)
    p.add_argument('--boundary-json',default=None)
    p.add_argument('--gap',type=int,default=0)
    p.add_argument('--C',type=float,nargs='+',default=[.1,1.,10.],help='Validation grid; single value fixes C')
    p.add_argument('--class-weight',choices=['none','balanced'],default='none')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--audit-only',action='store_true')
    a=p.parse_args()
    if len(set(a.folds))!=len(a.folds) or len(set(a.car_drone_ind))!=len(a.car_drone_ind):p.error('Duplicate folds/scenarios')
    if any(not np.isfinite(c) or c<=0 for c in a.C) or len(set(a.C))!=len(a.C):p.error('C must contain unique positive finite values')
    if a.batch_size<1 or (a.seq_len,a.channels)!=(100,19):p.error('Expected 100x19 input; batch size >0')
    if not 0<a.val_fraction<1 or a.gap<0:p.error('Invalid split options')
    import inspect
    sig=dict(args={k:v for k,v in vars(a).items() if k not in ('resume','audit_only','output_dir','car_drone_ind','folds')},
             mat_sha256=sha(a.mat_file),boundary_sha256=sha(a.boundary_json) if a.boundary_json else None,
             source_sha256=sha(__file__),split_sha256=sha(inspect.getfile(split_fold)),
             sklearn_version=sklearn.__version__,scipy_version=scipy.__version__)
    base=Path(a.output_dir)/a.interval
    for scenario in a.car_drone_ind:
        root=base/f'scenario_{scenario}'
        for fold in a.folds:
            ds,info=split_fold(a.mat_file,fold,scenario,a.val_fraction,a.boundary_json,a.gap)
            print('Split',scenario,fold,info['class_counts'],flush=True)
            if a.audit_only:continue
            dest=root/f'fold_{fold}'; dest.mkdir(parents=True,exist_ok=True)
            cfg=dest/'config.json'; done=dest/'completed.json'
            signature=dict(signature=sig,scenario=scenario,fold=fold,partition=info)
            if cfg.exists():
                if json.loads(cfg.read_text())!=signature:raise ValueError(f'Configuration changed: {dest}; choose another output directory')
                if not a.resume:raise FileExistsError(f'{dest} exists; use --resume')
            else:write_json(cfg,signature)
            if done.exists():
                if not all((dest/f).exists() for f in ['best.joblib','predictions.npz','validation_grid.csv','partition.json']):
                    raise RuntimeError(f'Missing completed artifacts: {dest}')
                print('Skip',dest,flush=True); continue
            write_json(dest/'partition.json',info)
            t=time.perf_counter()
            Xtr,ytr=collect(make_loader(ds['train'],a.batch_size),a)
            Xva,yva=collect(make_loader(ds['val'],a.batch_size),a)
            best=None; best_acc=-1.; chosen=None; grid=[]
            # Fit scaler on training data only; first candidate wins exact ties.
            for C in a.C:
                model=make_pipeline(StandardScaler(),SVC(C=C,kernel='rbf',gamma='scale',
                    class_weight=None if a.class_weight=='none' else 'balanced'))
                model.fit(Xtr,ytr)
                vm=metrics(yva,model.predict(Xva)); grid.append(dict(C=C,**vm))
                if vm['accuracy']>best_acc:
                    best=model; chosen=C; best_acc=float(vm['accuracy'])
            write_csv(dest/'validation_grid.csv',grid)
            atomic(dest/'best.joblib',lambda f:joblib.dump(best,f))
            # No held-out features or labels are used to choose C.
            Xte,yte=collect(make_loader(ds['test'],a.batch_size),a)
            pred=best.predict(Xte); cm=confusion_matrix(yte,pred,labels=[0,1])
            atomic(dest/'predictions.npz',lambda f:np.savez_compressed(f,labels=yte,predictions=pred,
                decision_scores=best.decision_function(Xte),confusion_matrix=cm,sample_index=info['test_indices']))
            row=dict(model='BandPower-SVM',scenario=scenario,interval=a.interval,fold=fold,repeat=1,
                n_train=len(ytr),n_val=len(yva),n_test=len(yte),features=Xtr.shape[1],
                best_C=chosen,best_val_acc=best_acc,**{k:float(v) for k,v in metrics(yte,pred).items()},
                tn=int(cm[0,0]),fp=int(cm[0,1]),fn=int(cm[1,0]),tp=int(cm[1,1]),seconds=time.perf_counter()-t)
            row.update(acc=row['accuracy'],bacc=row['balanced_accuracy'])
            write_json(done,row); print('TEST',row,flush=True); summarise(root,a.folds)
        if not a.audit_only:summarise(root,a.folds)
if __name__=='__main__':main()

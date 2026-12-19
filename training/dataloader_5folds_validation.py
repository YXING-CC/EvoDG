"""Ordered inner validation split of the original MATLAB outer folds.
No participant IDs are inferred. Optional JSON cutoffs are zero-based counts
of training rows before the validation suffix, verified externally by user.
"""
import json, warnings, math, hashlib
from pathlib import Path
import numpy as np
import scipy.io
import torch
from torch.utils.data import TensorDataset, DataLoader


def read_fold(path, fold, scenario):
    if scenario not in (1,2) or fold not in range(1,6):
        raise ValueError('Use binary scenarios 1/2 and folds 1..5')
    cells = scipy.io.loadmat(path)['Data_cell'][fold-1,0][0,:]
    offset = 6*(scenario-1)
    def read(i,j):
        seq = cells[i]
        y = np.asarray(cells[j]).reshape(-1)
        if seq.dtype != object: raise ValueError('Expected MATLAB cell array of EEG segments')
        x = np.stack([np.asarray(a,dtype=np.float32) for a in seq.ravel(order='F')])
        if x.shape != (len(y),100,19): raise ValueError(f'Unexpected shape: {x.shape}, labels {y.shape}')
        if not np.isfinite(x).all() or not np.isin(y,[0,1]).all(): raise ValueError('Nonfinite EEG or labels not 0/1')
        return x, y.astype(np.int64)
    return (*read(offset,offset+2), *read(offset+3,offset+5))


def split_fold(path, fold, scenario, val_fraction=.2, boundary_json=None, gap=0):
    x,y,xt,yt = read_fold(path,fold,scenario)
    if not 0 < val_fraction < 1 or gap < 0: raise ValueError('Invalid validation fraction/gap')
    n=len(y)
    cut=n-math.ceil(n*val_fraction)
    if boundary_json:
        spec=json.loads(Path(boundary_json).read_text())
        cut=int(spec[str(scenario)][str(fold)])
    if not 0 < cut-gap < cut+1 <= n or cut>=n: raise ValueError('Invalid split boundary')
    a=np.arange(cut-gap); b=np.arange(cut,n)
    splits={'train':(x[a],y[a]),'val':(x[b],y[b]),'test':(xt,yt)}
    counts={k:np.bincount(v[1],minlength=2).tolist() for k,v in splits.items()}
    if any(min(c)==0 for c in counts.values()): raise ValueError(f'Missing class in split: {counts}; inspect ordering and supply verified boundary, do not tune on test')
    # Exact duplicates only; this cannot detect overlapping windows or subjects.
    hashes={k:set(hashlib.sha256(row.tobytes()).digest() for row in v[0]) for k,v in splits.items()}
    duplicates={f'{a}_{b}':len(hashes[a]&hashes[b]) for a,b in [('train','val'),('train','test'),('val','test')]}
    if any(duplicates.values()): raise ValueError(f'Exact duplicate EEG segments across splits: {duplicates}; inspect export')
    info=dict(fold=fold,scenario=scenario,outer_train_count=n,cutoff=cut,gap=gap,
              train_indices=a.tolist(),val_indices=b.tolist(),excluded_indices=list(range(cut-gap,cut)),
              test_indices=list(range(len(yt))),class_counts=counts,exact_duplicate_counts=duplicates,
              boundary_source='user_supplied_cutoff' if boundary_json else 'ordered_tail_fraction',
              participant_independence_verified=False)
    warnings.warn('Participant independence cannot be verified from MATLAB arrays. Confirm export ordering and boundaries externally.')
    return {k:TensorDataset(torch.from_numpy(v[0]),torch.from_numpy(v[1])) for k,v in splits.items()},info


def make_loader(dataset,batch_size,shuffle=False,seed=42):
    return DataLoader(dataset,batch_size=batch_size,shuffle=shuffle,num_workers=0,
                      generator=torch.Generator().manual_seed(seed),drop_last=False)

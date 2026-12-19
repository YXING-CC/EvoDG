"""M9: EvoDG scalar evolution gate diagnostics and controlled graph-order ablation.
Place beside dataloader_5folds_validation.py, training_utils_validation.py
and the selected EEGEvoDualGraphGRU[_Lite].py. Uses the revised main
training partitions, seeds, loss and validation-only checkpoint selection.
See --help. No model source edits required.
"""
import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix


DEFAULTS = dict(num_windows=10, graph_topk=8, residual_scale=.5,
                residual_weight=.02, geom_weight=.05, geo_mode='full',
                graph_temperature=.7, graph_geom_mix=.2, aux_weight=.30,
                smooth_weight=.10, shared_weight=.10)
CORE = ['full', 'shuffled_windows']
METRICS = ['accuracy', 'macro_f1', 'balanced_accuracy', 'alpha_mean', 'alpha_sd',
           'alpha_within_sample_sd', 'graph_variation', 'row_error_mean',
           'row_error_max', 'graph_processing_order_variation']


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mat-file', default='Data/spilit_full_loop.mat')
    p.add_argument('--output-dir', default='results/evodg_m9_validation')
    p.add_argument('--car-drone-ind', type=int, nargs='+', choices=[1,2], default=[1])
    p.add_argument('--interval', default='unspecified', help='Label for this MAT file, e.g. 0-4s; does not select data.')
    p.add_argument('--configs', nargs='+', choices=['full', 'shuffled_windows', 'fixed_gate', 'no_smoothness'], default=CORE)
    p.add_argument('--folds', type=int, nargs='+', default=[1,2,3,4,5], choices=range(1,6), help='One-based fold IDs')
    p.add_argument('--num-repeats', type=int, default=3)
    p.add_argument('--num-epochs', type=int, default=50)
    p.add_argument('--base-seed', type=int, default=42)
    p.add_argument('--device', default='auto')
    p.add_argument('--model', choices=['EvoDG','EvoDG-Lite'], default='EvoDG-Lite')
    p.add_argument('--val-fraction', type=float, default=.2)
    p.add_argument('--boundary-json', default=None, help='Verified split boundaries, same as main experiment')
    p.add_argument('--gap', type=int, default=0)
    p.add_argument('--audit-only', action='store_true', help='Inspect partitions without training')

    p.add_argument('--sfreq', type=float, choices=[50,100], default=50)
    p.add_argument('--seq-len', type=int, default=100)
    p.add_argument('--feature-dim', type=int, default=19)
    p.add_argument('--local-window-size', type=int, default=20)
    p.add_argument('--temporal-branch-dim', type=int, default=8)
    p.add_argument('--node-dim', type=int, default=128)
    p.add_argument('--graph-hidden-dim', type=int, default=128)
    p.add_argument('--gru-hidden', type=int, default=128)
    p.add_argument('--gru-layers', type=int, default=3)
    p.add_argument('--dropout', type=float, default=.3)
    p.add_argument('--bidirectional', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--learning-rate', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--eta-min', type=float, default=1e-5)
    p.add_argument('--grad-clip', type=float, default=1.)
    p.add_argument('--label-smoothing', type=float, default=.05)
    
    p.add_argument('--resume', action='store_true', help='Skip completed runs and recover the latest finished epoch; requires identical settings')
    p.add_argument('--dry-run', action='store_true', help='Print planned experiments without importing model/data')
    p.add_argument('--num-windows', type=int, default=10)
    p.add_argument('--fixed-alpha', type=float, default=.5)
    p.add_argument('--metadata-csv', default=None, help='Optional CSV: scenario,fold,split,sample_index,participant_id; optional trial_id,cue_offset_s. Fold one-based; split=train/test (original outer partitions); sample_index zero-based in the original outer array. Must cover all outer samples.')
    
    p.add_argument('--plots', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--test-order-perturbation', action=argparse.BooleanOptionalAction, default=True, help='Additionally evaluate the trained full model with shuffled graph processing, without retraining; separate diagnostic, not primary comparison.')
    return p.parse_args()


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def init_weights(model):
    # Same initialisation as the original ablation trainer.
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.LSTM, nn.GRU)):
            for name, p in m.named_parameters():
                if 'weight_ih' in name: nn.init.xavier_normal_(p)
                elif 'weight_hh' in name: nn.init.orthogonal_(p)
                elif 'bias' in name: nn.init.zeros_(p)


def config(name):
    c = DEFAULTS.copy()
    if name == 'no_smoothness': c['smooth_weight'] = 0.
    return c


def bands_for(fs):
    # Same half-open band intervals as the original model. No gamma at 50 Hz.
    bands = [(4,8),(8,13),(13,min(30,fs/2))]
    if fs/2 >= 45: bands.append((30,45))
    if fs/2 <= 13: raise ValueError('Sampling frequency too low for beta band')
    return tuple(bands)


def build_model(a,c,device):
    if a.model == 'EvoDG-Lite':
        from EEGEvoDualGraphGRU_Lite import EEGEvoDualGraphGRU_Lite as Model
        extra = {}
    else:
        from EEGEvoDualGraphGRU import EEGEvoDualGraphGRU as Model
        extra = {'graph_hidden_dim':a.graph_hidden_dim}
    model = Model(input_dim=a.feature_dim,seq_len=a.seq_len,num_classes=2,
        sfreq=a.sfreq,num_windows=c['num_windows'],temporal_branch_dim=a.temporal_branch_dim,
        node_dim=a.node_dim,gru_hidden=a.gru_hidden,
        gru_layers=a.gru_layers,dropout=a.dropout,bidirectional=a.bidirectional,
        graph_topk=c['graph_topk'],graph_temperature=c['graph_temperature'],
        graph_geom_mix=c['graph_geom_mix'],residual_scale=c['residual_scale'],
        freq_bands=bands_for(a.sfreq),local_window_size=a.local_window_size,
        aux_loss_weight=c['aux_weight'],**extra)
    init_weights(model)
    return model.to(device)


def graph_terms(model,o):
    s,t,f = (o[k] for k in ('A_shared','A_temp','A_freq'))
    dt,df = o['Delta_temp'],o['Delta_freq']
    g = (1-model.geom_bias)[None,None]
    return dict(graph_smooth=(s[:,1:]-s[:,:-1]).square().mean() if s.size(1)>1 else s.new_zeros(()),
        graph_shared=(t-s).square().mean()+(f-s).square().mean(),
        graph_residual=dt.square().mean()+df.square().mean(),
        geo_shared=(g*s).mean(),geo_temp=(g*t).mean(),geo_freq=(g*f).mean(),
        geo_full=(g*(s+t+f)/3).mean())


def objective(model,o,y,c,ce):
    # Native objective and separately recorded unweighted diagnostics.
    terms=graph_terms(model,o)
    geo={'full':terms['geo_full'],'shared_only':terms['geo_shared'],
         'branches_only':(terms['geo_temp']+terms['geo_freq'])/2}[c['geo_mode']]
    lf,lt,lfr=(ce(o[k],y) for k in ('fused_logits','temp_logits','freq_logits'))
    # Native objective, identical to the revised main trainer.
    from importlib import import_module
    native = import_module(type(model).__module__).evo_dual_graph_loss
    loss,_=native(model,o,y,label_smoothing=ce.label_smoothing,
        aux_weight=c['aux_weight'],smooth_weight=c['smooth_weight'],
        shared_weight=c['shared_weight'],residual_weight=c['residual_weight'],
        geom_weight=c['geom_weight'])
    return loss,dict(loss_fused=lf,loss_temp=lt,loss_freq=lfr,loss_geo_selected=geo,**terms)


def batch_to_device(batch,a,device):
    x,y=batch
    x=x.to(device,dtype=torch.float32); y=y.to(device).long().reshape(-1)
    if x.ndim!=3 or tuple(x.shape[1:])!=(a.seq_len,a.feature_dim):
        raise ValueError(f'Expected [B,{a.seq_len},{a.feature_dim}], got {tuple(x.shape)}')
    if not torch.isfinite(x).all() or not ((y==0)|(y==1)).all():
        raise ValueError('Non-finite EEG or non-binary label')
    return x,y


def add_stats(acc,stats,n):
    for k,v in stats.items(): acc[k]=acc.get(k,0.)+float(v.detach())*n


class IndexedDataset(Dataset):
    """Attach dataset-relative indices; do not change EEG or labels."""
    def __init__(self, dataset, indices=None):
        self.dataset = dataset; self.indices = list(range(len(dataset))) if indices is None else list(indices)
        if len(self.indices)!=len(dataset): raise ValueError('Index mapping length mismatch')
    def __len__(self): return len(self.dataset)
    def __getitem__(self, i): return self.dataset[i], int(self.indices[i])


class IndexedCollate:
    def __init__(self, collate): self.collate = collate
    def __call__(self, batch):
        samples, ids = zip(*batch)
        x, y = self.collate(list(samples))
        return x, y, torch.tensor(ids, dtype=torch.long)


def indexed_loader(loader, indices=None):
    # Retain original sampler/batches, collation, RNG, workers and drop_last.
    kwargs = dict(batch_sampler=loader.batch_sampler, collate_fn=IndexedCollate(loader.collate_fn),
                  num_workers=loader.num_workers, pin_memory=loader.pin_memory,
                  worker_init_fn=loader.worker_init_fn, generator=loader.generator,
                  timeout=loader.timeout)
    if loader.num_workers:
        kwargs.update(persistent_workers=loader.persistent_workers,
                      prefetch_factor=loader.prefetch_factor,
                      multiprocessing_context=loader.multiprocessing_context)
    return DataLoader(IndexedDataset(loader.dataset, indices), **kwargs)


class GateMonitor:
    """Hooks preserve original forward implementation and parameter names.
    Alpha is weight on previous shared graph, not a node or edge attention map.
    Initial processing step has no gate and is recorded as NaN.
    A per-sample permutation affects only the graph learner. Restore all five
    outputs to chronological order before subsequent model layers and losses.
    """
    def __init__(self, model, mode, fixed_alpha):
        self.mode = mode; self.fixed_alpha = fixed_alpha
        self.gen = torch.Generator(device='cpu')
        self.gates = []; self.perm = None
        self.handles = [model.graph_learner.register_forward_pre_hook(self.pre),
                        model.graph_learner.state_gate.register_forward_hook(self.gate),
                        model.graph_learner.register_forward_hook(self.post)]

    def reset(self, seed): self.gen.manual_seed(seed)

    def pre(self, module, args):
        xt, xf = args
        if xt.shape != xf.shape or xt.ndim != 4: raise ValueError('Expected matched [B,W,C,D] graph inputs')
        b,w = xt.shape[:2]; self.gates = []
        if self.mode == 'shuffled_windows':
            # Separate RNG: shuffling does not consume model/dropout RNG.
            perm = torch.rand((b,w), generator=self.gen).argsort(dim=1)
            if w < 2: raise ValueError('Shuffling requires at least two graph windows')
            # Exclude identity permutations (extremely rare for W=10).
            identity = (perm == torch.arange(w)).all(1)
            perm[identity] = perm[identity].roll(1, dims=1)
            self.perm = perm.to(xt.device)
        else:
            self.perm = torch.arange(w, device=xt.device).expand(b,w)
        if self.mode != 'shuffled_windows': return None
        ix = self.perm[:,:,None,None].expand_as(xt)
        return xt.gather(1,ix), xf.gather(1,ix)

    def gate(self, module, args, out):
        if self.mode == 'fixed_gate': out = torch.full_like(out,self.fixed_alpha)
        self.gates.append(out.detach().reshape(out.size(0),-1))
        return out if self.mode == 'fixed_gate' else None

    def post(self, module, args, out):
        b,w = self.perm.shape
        if len(self.gates) != w-1 or any(g.shape != (b,1) for g in self.gates):
            raise RuntimeError('Expected original scalar gate with exactly W-1 calls; check model source')
        if not isinstance(out, tuple) or len(out)!=5: raise RuntimeError('Expected five graph outputs')
        self.alpha_processing = torch.cat([self.gates[0].new_full((b,1),float('nan')), *self.gates],1)
        inv = self.perm.argsort(dim=1)
        self.alpha_chronological = self.alpha_processing.gather(1,inv)
        s = out[0].detach()
        self.processing_variation = (s[:,1:]-s[:,:-1]).square().mean(dim=(1,2,3))
        if self.mode != 'shuffled_windows': return None
        return tuple(v.gather(1, inv[:,:,None,None].expand_as(v)) for v in out)

    def capture(self, o, ids, y):
        s = o['A_shared'].detach()
        # All diagnostics below use original chronological graph ordering,
        # except explicitly named processing-order variation.
        rows = torch.cat([(o[k].detach().sum(-1)-1).abs().flatten(1)
                          for k in ('A_shared','A_temp','A_freq')],1)
        return dict(sample_index=ids.cpu().numpy(), labels=y.detach().cpu().numpy(),
                    alpha_processing=self.alpha_processing.cpu().numpy(),
                    alpha_chronological=self.alpha_chronological.cpu().numpy(),
                    permutation=self.perm.cpu().numpy(),
                    graph_variation=(s[:,1:]-s[:,:-1]).square().mean(dim=(1,2,3)).cpu().numpy(),
                    row_error_mean=rows.mean(1).cpu().numpy(),
                    row_error_max=rows.max(1).values.cpu().numpy(),
                    graph_processing_order_variation=self.processing_variation.cpu().numpy(),
                    predictions=o['fused_logits'].detach().argmax(1).cpu().numpy(),
                    probabilities=o['fused_logits'].detach().softmax(1).cpu().numpy())

    def close(self):
        for h in self.handles: h.remove()


def merge_records(records):
    if not records: raise ValueError('Empty loader')
    return {k:np.concatenate([r[k] for r in records],axis=0) for k in records[0]}


def gate_metrics(r):
    al=r['alpha_processing'][:,1:]
    return dict(alpha_mean=float(al.mean()),alpha_sd=float(al.std()),
        alpha_within_sample_sd=float(al.std(axis=1).mean()),
        graph_variation=float(r['graph_variation'].mean()),
        row_error_mean=float(r['row_error_mean'].mean()),row_error_max=float(r['row_error_max'].max()),
        graph_processing_order_variation=float(r['graph_processing_order_variation'].mean()))


def metadata_for(a, n, scenario, fold, split):
    result={}
    if a.metadata_csv:
        with open(a.metadata_csv,newline='') as f:
            reader=csv.DictReader(f)
            required={'scenario','fold','split','sample_index','participant_id'}
            if not required.issubset(reader.fieldnames or []): raise ValueError('Metadata CSV missing required columns')
            for row in reader:
                if int(row['scenario'])==scenario and int(row['fold'])==fold and row['split']==split:
                    i=int(row['sample_index'])
                    if i in result or not 0<=i<n or not row['participant_id'].strip(): raise ValueError('Invalid/duplicate metadata index or empty participant ID')
                    result[i]=row
        if len(result)!=n: raise ValueError(f'Metadata covers {len(result)}/{n} samples for scenario={scenario}, fold={fold}, split={split}')
    return result


def attach_metadata(r, meta):
    if not meta: return r
    ids=r['sample_index']
    for k in ('participant_id','trial_id','cue_offset_s'):
        if k in next(iter(meta.values())):
            r[k]=np.array([meta[int(i)].get(k,'') for i in ids],dtype=str)
    return r


def window_rows(r, epoch, split, subject=False):
    rows=[]
    participants=np.unique(r['participant_id']) if subject and 'participant_id' in r else ['ALL']
    for pid in participants:
        mask=np.ones(len(r['labels']),dtype=bool) if pid=='ALL' else r['participant_id']==pid
        for label in ('all',0,1):
            keep=mask if label=='all' else mask & (r['labels']==label)
            if not keep.any(): continue
            for order in ('chronological','processing'):
                vals=r['alpha_'+order][keep]
                for w in range(vals.shape[1]):
                    v=vals[:,w]; v=v[np.isfinite(v)]
                    if not len(v): continue
                    rows.append(dict(epoch=epoch,split=split,participant_id=pid,label=label,order=order,window=w+1,n=len(v),mean=float(v.mean()),sd=float(v.std()),median=float(np.median(v)),q25=float(np.quantile(v,.25)),q75=float(np.quantile(v,.75))))
    return rows


def train_epoch(model,loader,opt,ce,c,a,device,monitor):
    model.train(); totals={}; n=0; correct=0; records=[]
    for x,y,ids in loader:
        x,y=batch_to_device((x,y),a,device)
        opt.zero_grad(set_to_none=True)
        o=model(x); loss,terms=objective(model,o,y,c,ce)
        if not torch.isfinite(loss): raise FloatingPointError('Non-finite training loss')
        records.append(monitor.capture(o,ids,y))
        loss.backward()
        if a.grad_clip>0: nn.utils.clip_grad_norm_(model.parameters(),a.grad_clip,error_if_nonfinite=True)
        opt.step(); b=y.numel(); n+=b; correct+=int((o['fused_logits'].argmax(1)==y).sum())
        add_stats(totals,dict(loss=loss,**terms),b)
    r=merge_records(records)
    return dict(train_accuracy=correct/n,**{k:v/n for k,v in totals.items()},**gate_metrics(r)),r


@torch.no_grad()
def evaluate(model,loader,c,a,device,monitor):
    model.eval(); records=[]
    for x,y,ids in loader:
        x,y=batch_to_device((x,y),a,device); o=model(x)
        records.append(monitor.capture(o,ids,y))
    r=merge_records(records); y=r['labels']; pred=r['predictions']
    if set(y.tolist())!={0,1}: raise ValueError('Both classes required in evaluation partition')
    if len(y)!=len(loader.dataset) or len(np.unique(r['sample_index']))!=len(y): raise ValueError('Evaluation loader must cover every sample exactly once')
    metrics=gate_metrics(r)
    metrics.update(accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,labels=[0,1],average='macro',zero_division=0),balanced_accuracy=balanced_accuracy_score(y,pred))
    return metrics,r


def write_csv(path,rows):
    if not rows: return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def atomic_json(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2)); tmp.replace(path)


def run(a,name,scenario,repeat,fold,out,device,datasets,info):
    from dataloader_5folds_validation import make_loader
    from training_utils_validation import atomic, save, cpu_state, rng_state, restore_rng
    c=config(name); c['num_windows']=a.num_windows
    # Match revised main training exactly, including its one-based fold IDs.
    seed=a.base_seed+1000*(repeat-1)+fold
    def loader(split,epoch=0):
        return indexed_loader(make_loader(datasets[split],a.batch_size,split=='train',
                             seed+epoch*100000 if split=='train' else 42),
                             info[split+'_indices'])
    meta=metadata_for(a,info['outer_train_count'],scenario,fold,'train')
    test_meta=metadata_for(a,len(datasets['test']),scenario,fold,'test')
    train_meta={i:meta[i] for i in info['train_indices']} if meta else {}
    val_meta={i:meta[i] for i in info['val_indices']} if meta else {}
    if meta and test_meta:
        parts=[set(v['participant_id'] for v in m.values()) for m in (train_meta,val_meta,test_meta)]
        if any(parts[i]&parts[j] for i,j in ((0,1),(0,2),(1,2))):
            raise ValueError('Participant overlap across train/validation/test; supply verified boundaries')
    seed_all(seed); model=build_model(a,c,device)
    monitor=GateMonitor(model,name,a.fixed_alpha)
    opt=torch.optim.AdamW(model.parameters(),lr=a.learning_rate,betas=(.9,.999),weight_decay=a.weight_decay)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.num_epochs,eta_min=a.eta_min)
    ce=nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
    history=[]; window_stats=[]; subject_stats=[]; start=time.monotonic()
    gate_dir=out/'gates'; gate_dir.mkdir(exist_ok=True)
    latest=out/'latest.pth'; best_path=out/'best.pth'
    best=None; best_epoch=0; best_acc=-1.; first_epoch=1
    def npz(path,r):
        atomic(path,lambda f:np.savez_compressed(f,**r))
    def flush_history():
        write_csv(out/'epoch_history.csv',history)
        write_csv(out/'gate_by_window.csv',window_stats)
        if subject_stats: write_csv(out/'gate_by_subject.csv',subject_stats)
    try:
        if latest.exists():
            if not a.resume: raise FileExistsError('Use --resume for an existing run')
            state=torch.load(latest,map_location='cpu',weights_only=False)
            model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
            sch.load_state_dict(state['scheduler'])
            best=state['best']; best_epoch=state['best_epoch']; best_acc=state['best_acc']
            history=state['history']; window_stats=state['window_stats']; subject_stats=state['subject_stats']
            first_epoch=state['epoch']+1; restore_rng(state['rng']); del state
            flush_history(); print('Resume',out,'epoch',first_epoch,flush=True)
        for epoch in range(first_epoch,a.num_epochs+1):
            monitor.reset(seed+1000000+epoch)
            stats,r=train_epoch(model,loader('train',epoch),opt,ce,c,a,device,monitor)
            attach_metadata(r,train_meta); npz(gate_dir/f'train_epoch_{epoch:04d}.npz',r)
            window_stats.extend(window_rows(r,epoch,'train_online'))
            if train_meta: subject_stats.extend(window_rows(r,epoch,'train_online',subject=True))
            # Keep validation permutation identical across epochs (and matched across configs).
            monitor.reset(seed+1500000)
            va,vr=evaluate(model,loader('val'),c,a,device,monitor)
            attach_metadata(vr,val_meta); npz(gate_dir/f'val_epoch_{epoch:04d}.npz',vr)
            window_stats.extend(window_rows(vr,epoch,'validation'))
            if val_meta: subject_stats.extend(window_rows(vr,epoch,'validation',subject=True))
            if va['accuracy']>best_acc:
                best_acc=float(va['accuracy']); best_epoch=epoch; best=cpu_state(model)
            history.append(dict(epoch=epoch,learning_rate=opt.param_groups[0]['lr'],
                best_epoch=best_epoch,best_val_acc=best_acc,**stats,
                **{'val_'+k:float(v) for k,v in va.items()}))
            sch.step()
            # Atomic recovery point includes RNG, model, optimizer, scheduler and diagnostic histories.
            save(latest,dict(epoch=epoch,model=cpu_state(model),optimizer=opt.state_dict(),
                scheduler=sch.state_dict(),best=best,best_epoch=best_epoch,best_acc=best_acc,
                history=history,window_stats=window_stats,subject_stats=subject_stats,rng=rng_state()))
            save(best_path,dict(model=best,epoch=best_epoch,val_acc=best_acc))
            flush_history()
            print(f'{name} scenario={scenario} repeat={repeat} fold={fold} epoch={epoch}/{a.num_epochs} train_acc={stats["train_accuracy"]:.4f} val_acc={va["accuracy"]:.4f} best={best_acc:.4f} (epoch {best_epoch}) alpha={stats["alpha_mean"]:.4f}',flush=True)
        # Selection has finished. Evaluate held-out test only at the selected checkpoint.
        model.load_state_dict(best)
        save(best_path,dict(model=best,epoch=best_epoch,val_acc=best_acc))
        monitor.reset(seed+2000000); metrics,r=evaluate(model,loader('test'),c,a,device,monitor)
        attach_metadata(r,test_meta); npz(gate_dir/'test_best.npz',r)
        window_stats.extend(window_rows(r,best_epoch,'test_best'))
        if test_meta: subject_stats.extend(window_rows(r,best_epoch,'test_best',subject=True))
        flush_history()
        y=r['labels']; pred=r['predictions']; cm=confusion_matrix(y,pred,labels=[0,1])
        npz(out/'predictions.npz',dict(labels=y,predictions=pred,confusion_matrix=cm,sample_index=r['sample_index'],probabilities=r['probabilities']))
        if name=='full' and a.test_order_perturbation:
            # Pre-specified inference diagnostic, not used for model selection.
            monitor.mode='shuffled_windows'; monitor.reset(seed+2000000)
            extra,rr=evaluate(model,loader('test'),c,a,device,monitor); attach_metadata(rr,test_meta)
            npz(gate_dir/'test_shuffled_inference.npz',rr)
            atomic_json(out/'test_shuffled_inference.json',{k:float(v) for k,v in extra.items()})
        row=dict(config=name,model=a.model,scenario=scenario,interval=a.interval,repeat=repeat,
                 fold=fold,seed=seed,epoch=best_epoch,best_epoch=best_epoch,best_val_acc=best_acc,
                 n_train=len(datasets['train']),n_val=len(datasets['val']),n_test=len(y),
                 tn=int(cm[0,0]),fp=int(cm[0,1]),fn=int(cm[1,0]),tp=int(cm[1,1]),
                 parameters=sum(p.numel() for p in model.parameters()),
                 elapsed_seconds=time.monotonic()-start,**c,**{k:float(v) for k,v in metrics.items()})
        if name=='full' and a.test_order_perturbation:
            row.update({'shuffled_inference_'+k:float(v) for k,v in extra.items()})
        atomic_json(out/'completed.json',row)
        print(f'TEST {name}: ACC={row["accuracy"]:.4f} F1={row["macro_f1"]:.4f} BACC={row["balanced_accuracy"]:.4f} alpha={row["alpha_mean"]:.4f}',flush=True)
        return row
    finally:
        monitor.close()


def summarise(root,rows,expected):
    write_csv(root/'fold_results.csv',rows)
    # Report across-run statistics and separately report between-fold SD.
    groups={}; control={}; paired=[]
    for r in rows:
        groups.setdefault((r['scenario'],r['config']),[]).append(r)
        if r['config']=='full': control[(r['scenario'],r['repeat'],r['fold'])]=r
    for r in rows:
        if r['config']=='full': continue
        b=control.get((r['scenario'],r['repeat'],r['fold']))
        if b is None: continue
        paired.append(dict(scenario=r['scenario'],config=r['config'],repeat=r['repeat'],fold=r['fold'],**{'delta_'+m+'_pp':100*(r[m]-b[m]) for m in METRICS[:3]}))
    write_csv(root/'paired_differences.csv',paired)
    summary=[]
    for (scenario,name),rr in groups.items():
        ff={}
        for r in rr: ff.setdefault(r['fold'],[]).append(r)
        s=dict(scenario=scenario,interval=rr[0]['interval'],config=name,completed_runs=len(rr),completed_folds=len(ff),expected_runs=expected,complete=len(rr)==expected,**config(name))
        s["num_windows"]=rr[0]["num_windows"]
        for m in METRICS:
            v=np.array([np.mean([r[m] for r in fr]) for fr in ff.values()]); scale=100 if m in METRICS[:3] else 1
            all_runs=np.array([r[m] for r in rr])
            s[m+'_mean']=float(all_runs.mean()*scale); s[m+'_sd']=float(all_runs.std(ddof=0)*scale)
            s[m+'_fold_mean']=float(v.mean()*scale); s[m+'_fold_mean_sd']=float(v.std(ddof=1)*scale) if len(v)>1 else ''
        pp=[p for p in paired if p['scenario']==scenario and p['config']==name]
        for m in METRICS[:3]:
            k='delta_'+m+'_pp'; pf={}
            for p in pp: pf.setdefault(p['fold'],[]).append(p[k])
            s[k]=float(np.mean([np.mean(v) for v in pf.values()])) if pf else (0. if name=='full' else '')
        s['paired_runs']=len(pp) if name!='full' else len(rr)
        summary.append(s)
    write_csv(root/'summary.csv',summary)
    inference=[]
    for (scenario,name),rr in groups.items():
        if name!='full': continue
        rr=[r for r in rr if 'shuffled_inference_accuracy' in r]
        if not rr: continue
        q=dict(scenario=scenario,interval=rr[0]['interval'],completed_runs=len(rr),
               expected_runs=expected,complete=len(rr)==expected)
        for m in METRICS:
            scale=100 if m in METRICS[:3] else 1
            full=np.array([r[m] for r in rr])*scale
            shuffled=np.array([r['shuffled_inference_'+m] for r in rr])*scale
            q.update({m+'_full_mean':float(full.mean()),m+'_shuffled_mean':float(shuffled.mean()),
                      m+'_shuffled_sd':float(shuffled.std(ddof=0)),m+'_delta_mean':float((shuffled-full).mean())})
        inference.append(q)
    write_csv(root/'inference_perturbation_summary.csv',inference)
    lines=['Descriptive M9 graph-order results; metrics in percent, differences in percentage points.', 'Primary mean and population SD across all runs (as main trainer); separate sample SD of seed-averaged fold means; no independence or significance claims.', 'Partial runs are included: check completed_runs before publication.', 'scenario | config | ACC mean ± SD | Macro-F1 mean ± SD | BACC mean ± SD']
    for s in summary:
        fmt=lambda m: f'{s[m+"_mean"]:.2f} ± {s[m+"_sd"]:.2f}' if s[m+'_sd']!='' else f'{s[m+"_mean"]:.2f} (one fold)'
        lines.append(f'{s["scenario"]} | {s["config"]} | '+ ' | '.join(fmt(m) for m in METRICS[:3]))
    (root/'summary.txt').write_text('\n'.join(lines)+'\n')


def make_plots(root,rows):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('Matplotlib unavailable: CSV/NPZ results saved; skipping figures'); return
    for scenario in sorted({r['scenario'] for r in rows}):
        for name in sorted({r['config'] for r in rows if r['scenario']==scenario}):
            rr=[r for r in rows if r['scenario']==scenario and r['config']==name]
            paths=[root/f'scenario_{scenario}'/name/f'repeat_{r["repeat"]}_fold_{r["fold"]}' for r in rr]
            figdir=root/'figures'; figdir.mkdir(exist_ok=True)
            records=[]
            for path in paths:
                with np.load(path/'gates/test_best.npz') as z: records.append({k:z[k] for k in z.files})
            z={k:np.concatenate([r[k] for r in records]) for k in records[0]}
            w=z['alpha_chronological'].shape[1]
            fig,ax=plt.subplots(figsize=(8,4))
            for label,offset in [(0,-.16),(1,.16)]:
                v=z['alpha_chronological'][z['labels']==label]; data=[]; pos=[]
                for j in range(w):
                    d=v[:,j]; d=d[np.isfinite(d)]
                    if len(d): data.append(d); pos.append(j+1+offset)
                if data:
                    bp=ax.boxplot(data,positions=pos,widths=.28,patch_artist=True,showfliers=False,manage_ticks=False)
                    colour='tab:blue' if label==0 else 'tab:orange'
                    for patch in bp['boxes']: patch.set_facecolor(colour); patch.set_alpha(.45)
                    ax.plot([],[],color=colour,label='Pre-cue' if label==0 else 'Post-cue')
            ax.set(xticks=range(1,w+1),ylim=(0,1),xlabel='Internal graph window (chronological)',ylabel='Evolution gate alpha',title=f'Scenario {scenario} — {name} — validation-selected checkpoint')
            ax.legend(); fig.tight_layout(); fig.savefig(figdir/f'scenario_{scenario}_{name}_test_windows.png',dpi=300); plt.close(fig)
            # Gate training dynamics: fold/run means, descriptive across-run SD.
            histories=[]
            for path in paths:
                with (path/'epoch_history.csv').open() as f: histories.append(list(csv.DictReader(f)))
            values=np.array([[float(row['alpha_mean']) for row in h] for h in histories]); epochs=np.arange(1,values.shape[1]+1)
            fig,ax=plt.subplots(figsize=(8,4)); mean=values.mean(0); sd=values.std(0)
            ax.plot(epochs,mean); ax.fill_between(epochs,np.maximum(0,mean-sd),np.minimum(1,mean+sd),alpha=.2)
            ax.set(xlabel='Epoch',ylabel='Mean online training gate alpha',ylim=(0,1),title=f'Scenario {scenario} — {name} — across-run mean ± SD'); fig.tight_layout(); fig.savefig(figdir/f'scenario_{scenario}_{name}_train_epochs.png',dpi=300); plt.close(fig)
            if 'participant_id' in z:
                participants=np.unique(z['participant_id']); matrix=[]; csvrows=[]
                for pid in participants:
                    v=z['alpha_chronological'][z['participant_id']==pid]; row=[]
                    for j in range(w):
                        d=v[:,j]; d=d[np.isfinite(d)]; m=float(d.mean()) if len(d) else float('nan'); row.append(m)
                        csvrows.append(dict(participant_id=pid,window=j+1,n=len(d),mean=m))
                    matrix.append(row)
                write_csv(figdir/f'scenario_{scenario}_{name}_subject_means.csv',csvrows)
                fig,ax=plt.subplots(figsize=(8,max(4,.3*len(participants)))); im=ax.imshow(np.array(matrix),aspect='auto',vmin=0,vmax=1)
                ax.set(xticks=range(w),xticklabels=range(1,w+1),yticks=range(len(participants)),yticklabels=participants,xlabel='Internal graph window',title='Held-out participant means'); fig.colorbar(im,ax=ax,label='alpha'); fig.tight_layout(); fig.savefig(figdir/f'scenario_{scenario}_{name}_subject_heatmap.png',dpi=300); plt.close(fig)


def main():
    a=parse_args()
    if min(a.num_epochs,a.num_repeats,a.batch_size,a.seq_len,a.feature_dim,a.local_window_size)<=0: raise ValueError('Positive sizes required')
    if a.num_windows<2 or not 0<=a.fixed_alpha<=1: raise ValueError('Require W>=2 and alpha in [0,1]')
    if not 0<a.val_fraction<1 or a.gap<0: raise ValueError('Invalid validation split settings')
    if a.sfreq<=0 or a.local_window_size>a.seq_len: raise ValueError('Invalid FFT settings')
    for key in ['configs','folds','car_drone_ind']:
        if len(set(getattr(a,key)))!=len(getattr(a,key)): raise ValueError(f'Duplicate {key}')
    for name in a.configs:
        c=config(name); c['num_windows']=a.num_windows
        if a.seq_len%c['num_windows'] or not 1<=c['graph_topk']<=a.feature_dim: raise ValueError(f'Invalid configuration {name}')
        print(name,c)
    print('Total training runs:',len(a.configs)*len(a.folds)*len(a.car_drone_ind)*a.num_repeats)
    print(f'EEG sampling frequency {a.sfreq} Hz; segment duration {a.seq_len/a.sfreq:g} s; bands {bands_for(a.sfreq)}; FFT length {a.local_window_size} samples.')
    if a.dry_run: return
    if (a.seq_len,a.feature_dim)!=(100,19): raise ValueError('Current validation MAT loader requires 100 samples and 19 channels')
    device=torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    if device.type=='cuda' and (not torch.cuda.is_available() or (device.index or 0)>=torch.cuda.device_count()): raise ValueError(f'Unavailable GPU {device}')
    if not Path(a.mat_file).is_file(): raise FileNotFoundError(a.mat_file)
    from dataloader_5folds_validation import split_fold
    if a.audit_only:
        for scenario in a.car_drone_ind:
            for fold in a.folds:
                _,info=split_fold(a.mat_file,fold,scenario,a.val_fraction,a.boundary_json,a.gap)
                print(scenario,fold,info['class_counts'],info['boundary_source'])
        return
    root=Path(a.output_dir)/Path(a.mat_file).stem; root.mkdir(parents=True,exist_ok=True)
    settings={k:v for k,v in vars(a).items() if k not in ('resume','dry_run','audit_only')}
    settings.update(defaults=DEFAULTS,model_selection='highest_validation_accuracy_first_tie',resolved_device=str(device),torch_version=str(torch.__version__))
    # Hash source files and MAT dataset to guard against accidental resume with different inputs.
    import importlib.util
    for mod in (('EEGEvoDualGraphGRU_Lite' if a.model=='EvoDG-Lite' else 'EEGEvoDualGraphGRU'),'dataloader_5folds_validation','training_utils_validation'):
        spec=importlib.util.find_spec(mod)
        if spec is None or not spec.origin: raise ImportError(f'Missing {mod}.py')
        settings[mod+'_sha256']=hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest()
    with open(a.mat_file,'rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    settings['mat_sha256']=h.hexdigest()
    settings['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if a.metadata_csv: settings['metadata_sha256']=hashlib.sha256(Path(a.metadata_csv).read_bytes()).hexdigest()
    if a.boundary_json: settings['boundary_sha256']=hashlib.sha256(Path(a.boundary_json).read_bytes()).hexdigest()
    manifest=root/'run_config.json'
    settings=json.loads(json.dumps(settings))
    if manifest.exists():
        if not a.resume: raise FileExistsError('Output already exists; use --resume or another directory')
        if json.loads(manifest.read_text())!=settings: raise ValueError('Resume settings differ; use original options or new directory')
    else: atomic_json(manifest,settings)
    results={}
    for path in root.glob('scenario_*/*/repeat_*_fold_*/completed.json'):
        r=json.loads(path.read_text()); results[(r['scenario'],r['config'],r['repeat'],r['fold'])]=r
    rows=list(results.values())
    expected=a.num_repeats*len(a.folds)
    for scenario in a.car_drone_ind:
        for name in a.configs:
            for repeat in range(1,a.num_repeats+1):
                for fold in a.folds:
                    out=root/f'scenario_{scenario}'/name/f'repeat_{repeat}_fold_{fold}'; out.mkdir(parents=True,exist_ok=True)
                    done=out/'completed.json'
                    if done.exists():
                        if not all((out/f).exists() for f in ['best.pth','latest.pth','predictions.npz','gates/test_best.npz']):
                            raise RuntimeError(f'Incomplete saved artifacts: {out}')
                        r=json.loads(done.read_text()); print('Resume: skipping',out)
                    else:
                        datasets,info=split_fold(a.mat_file,fold,scenario,a.val_fraction,a.boundary_json,a.gap)
                        atomic_json(out/'partition.json',info)
                        print('Split',scenario,fold,info['class_counts'],flush=True)
                        r=run(a,name,scenario,repeat,fold,out,device,datasets,info)
                    results[(scenario,name,repeat,fold)]=r; rows=list(results.values()); summarise(root,rows,expected)
    if a.plots: make_plots(root,rows)
    print((root/'summary.txt').read_text()); print('Results:',root.resolve())
    if not a.metadata_csv: print('NOTE: participant independence cannot be verified from MAT arrays. No per-subject plots; indices refer to original outer train/test arrays.')


if __name__=='__main__': main()

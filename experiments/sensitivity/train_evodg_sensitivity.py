"""M8: one-at-a-time EvoDG sensitivity and geometry-loss scope experiments.
Place next to original EEGEvoDualGraphGRU.py and dataloader_5folds.py.
No changes to either dependency. Final-epoch evaluation, matched folds/seeds.
Run --help for options; use a separate output directory per temporal interval.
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
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix


DEFAULTS = dict(num_windows=10, graph_topk=8, residual_scale=.5,
                residual_weight=.02, geom_weight=.05, geo_mode='full',
                graph_temperature=.7, graph_geom_mix=.2, aux_weight=.30,
                smooth_weight=.10, shared_weight=.10)
SWEEPS = {
    'W5': ('num_windows', 5), 'W20': ('num_windows', 20),
    'topk4': ('graph_topk', 4), 'topk12': ('graph_topk', 12),
    'rho025': ('residual_scale', .25), 'rho100': ('residual_scale', 1.),
    'res0': ('residual_weight', 0.), 'res010': ('residual_weight', .10),
    'geo0': ('geom_weight', 0.), 'geo010': ('geom_weight', .10),
    'geo_shared': ('geo_mode', 'shared_only'), 'geo_branches': ('geo_mode', 'branches_only'),
    # Optional extensions; not included in the default sweep.
    'tau03': ('graph_temperature', .3), 'tau10': ('graph_temperature', 1.),
    'geom_mix0': ('graph_geom_mix', 0.), 'geom_mix04': ('graph_geom_mix', .4),
    'aux0': ('aux_weight', 0.), 'aux06': ('aux_weight', .6),
    'smooth0': ('smooth_weight', 0.), 'smooth02': ('smooth_weight', .2),
    'shared0': ('shared_weight', 0.), 'shared02': ('shared_weight', .2),
}
CORE = ['full', *list(SWEEPS)[:12]]
METRICS = ['accuracy', 'macro_f1', 'balanced_accuracy', 'residual_abs', 'residual_rms',
           'residual_bound_fraction', 'geo_shared', 'geo_temp', 'geo_freq',
           'geo_full', 'graph_smooth', 'graph_shared', 'graph_residual',
           'degree_shared', 'degree_temp', 'degree_freq']


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mat-file', default='Data/spilit_full_loop.mat')
    p.add_argument('--output-dir', default='results/evodg_sensitivity')
    p.add_argument('--car-drone-ind', type=int, nargs='+', default=[1])
    p.add_argument('--interval', default='unspecified', help='Label for this MAT file, e.g. 0-4s; does not select data.')
    p.add_argument('--configs', nargs='+', choices=['full', *SWEEPS], default=CORE)
    p.add_argument('--folds', type=int, nargs='+', default=[1,2,3,4,5], choices=range(1,6), help='One-based fold IDs')
    p.add_argument('--num-repeats', type=int, default=1, help='Use 6 to match historical trainer')
    p.add_argument('--num-epochs', type=int, default=100)
    p.add_argument('--base-seed', type=int, default=42)
    p.add_argument('--device', default='auto')
    p.add_argument('--sfreq', type=float, default=100, help='Historical trainer default; set actual processed EEG sampling rate')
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
    p.add_argument('--save-checkpoints', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--resume', action='store_true', help='Skip completed runs; requires identical run settings')
    p.add_argument('--dry-run', action='store_true', help='Print planned sweep without importing model/data')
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
    if name != 'full':
        k, v = SWEEPS[name]; c[k] = v
    return c


def bands_for(fs):
    # Same half-open band intervals as the original model. No gamma at 50 Hz.
    bands = [(4,8),(8,13),(13,min(30,fs/2))]
    if fs/2 >= 45: bands.append((30,45))
    if fs/2 <= 13: raise ValueError('Sampling frequency too low for beta band')
    return tuple(bands)


def build_model(a,c,device):
    from EEGEvoDualGraphGRU import EEGEvoDualGraphGRU
    model = EEGEvoDualGraphGRU(input_dim=a.feature_dim,seq_len=a.seq_len,num_classes=2,
        sfreq=a.sfreq,num_windows=c['num_windows'],temporal_branch_dim=a.temporal_branch_dim,
        node_dim=a.node_dim,graph_hidden_dim=a.graph_hidden_dim,gru_hidden=a.gru_hidden,
        gru_layers=a.gru_layers,dropout=a.dropout,bidirectional=a.bidirectional,
        graph_topk=c['graph_topk'],graph_temperature=c['graph_temperature'],
        graph_geom_mix=c['graph_geom_mix'],residual_scale=c['residual_scale'],
        freq_bands=bands_for(a.sfreq),local_window_size=a.local_window_size,
        aux_loss_weight=c['aux_weight'])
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
    # Exact original seven-term objective, except for explicit geometry-scope variants.
    terms=graph_terms(model,o)
    geo={'full':terms['geo_full'],'shared_only':terms['geo_shared'],
         'branches_only':(terms['geo_temp']+terms['geo_freq'])/2}[c['geo_mode']]
    lf,lt,lfr=(ce(o[k],y) for k in ('fused_logits','temp_logits','freq_logits'))
    loss=lf+c['aux_weight']*lt+c['aux_weight']*lfr+c['smooth_weight']*terms['graph_smooth']+c['shared_weight']*terms['graph_shared']+c['residual_weight']*terms['graph_residual']+c['geom_weight']*geo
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


def train_epoch(model,loader,opt,ce,c,a,device):
    model.train(); totals={}; n=0; correct=0
    for batch in loader:
        x,y=batch_to_device(batch,a,device)
        opt.zero_grad(set_to_none=True)
        o=model(x); loss,terms=objective(model,o,y,c,ce)
        if not torch.isfinite(loss): raise FloatingPointError('Non-finite training loss')
        loss.backward()
        if a.grad_clip>0: nn.utils.clip_grad_norm_(model.parameters(),a.grad_clip)
        opt.step(); b=y.numel(); n+=b; correct+=int((o['fused_logits'].argmax(1)==y).sum())
        add_stats(totals,dict(loss=loss,**terms),b)
    if n==0: raise ValueError('Empty training loader')
    return dict(train_accuracy=correct/n,**{k:v/n for k,v in totals.items()})


@torch.no_grad()
def evaluate(model,loader,c,a,device):
    model.eval(); totals={}; labels=[]; preds=[]; n=0
    for batch in loader:
        x,y=batch_to_device(batch,a,device); o=model(x); b=y.numel(); n+=b
        labels.append(y.cpu().numpy()); preds.append(o['fused_logits'].argmax(1).cpu().numpy())
        dt,df=o['Delta_temp'],o['Delta_freq']
        rho=c['residual_scale']; stats=graph_terms(model,o)
        stats.update(residual_abs=(dt.abs().mean()+df.abs().mean())/2,
            residual_bound_fraction=((dt.abs()>=.95*rho).float().mean()+(df.abs()>=.95*rho).float().mean())/2 if rho>0 else dt.new_zeros(()))
        for key,tag in [('A_shared','shared'),('A_temp','temp'),('A_freq','freq')]:
            adj=o[key]; eye=torch.eye(adj.size(-1),device=adj.device,dtype=torch.bool)
            stats['degree_'+tag]=((adj>1e-8)&~eye).sum(-1).float().mean()
        add_stats(totals,stats,b)
    if n==0: raise ValueError('Empty test loader')
    y=np.concatenate(labels); pred=np.concatenate(preds)
    if set(y.tolist())!={0,1}: raise ValueError('Both classes required in test fold')
    r={k:v/n for k,v in totals.items()}; r['residual_rms']=np.sqrt(r['graph_residual']/2)
    r.update(accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,labels=[0,1],average='macro',zero_division=0),balanced_accuracy=balanced_accuracy_score(y,pred))
    return r,y,pred


def write_csv(path,rows):
    if not rows: return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def atomic_json(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2)); tmp.replace(path)


def loader_seed(loader,seed):
    for obj in [loader,getattr(loader,'sampler',None),getattr(getattr(loader,'batch_sampler',None),'sampler',None)]:
        gen=getattr(obj,'generator',None)
        if gen is not None: gen.manual_seed(seed)


def run(a,name,scenario,repeat,fold,out,device):
    from dataloader_5folds import get_dataloader
    c=config(name); seed=a.base_seed+(repeat-1)*100+fold-1
    seed_all(seed)
    kw=dict(file_path=a.mat_file,fold=fold-1,car_drone_ind=scenario,batch_size=a.batch_size)
    train=get_dataloader(split='train',shuffle=True,**kw)
    test=get_dataloader(split='test',shuffle=False,**kw)
    if getattr(test,'drop_last',False): raise ValueError('Test loader drops samples')
    seed_all(seed); model=build_model(a,c,device)
    seed_all(seed); loader_seed(train,seed); loader_seed(test,seed+100000)
    opt=torch.optim.AdamW(model.parameters(),lr=a.learning_rate,betas=(.9,.999),weight_decay=a.weight_decay)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.num_epochs,eta_min=a.eta_min)
    ce=nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
    history=[]; start=time.monotonic()
    for epoch in range(1,a.num_epochs+1):
        stats=train_epoch(model,train,opt,ce,c,a,device)
        history.append(dict(epoch=epoch,learning_rate=opt.param_groups[0]['lr'],**stats)); sch.step()
        print(f'{name} scenario={scenario} repeat={repeat} fold={fold} epoch={epoch}/{a.num_epochs} loss={stats["loss"]:.5f} train_acc={stats["train_accuracy"]:.4f}',flush=True)
        write_csv(out/'epoch_history.csv',history)
    metrics,y,pred=evaluate(model,test,c,a,device)
    cm=confusion_matrix(y,pred,labels=[0,1]); np.savez_compressed(out/'predictions.npz',labels=y,predictions=pred,confusion_matrix=cm)
    if a.save_checkpoints: torch.save(dict(state_dict=model.state_dict(),config=c,args=vars(a),seed=seed,epoch=a.num_epochs),out/'final.pth')
    row=dict(config=name,scenario=scenario,interval=a.interval,repeat=repeat,fold=fold,seed=seed,epoch=a.num_epochs,n_train=len(train.dataset),n_test=len(y),tn=int(cm[0,0]),fp=int(cm[0,1]),fn=int(cm[1,0]),tp=int(cm[1,1]),parameters=sum(p.numel() for p in model.parameters()),elapsed_seconds=time.monotonic()-start,**c,**{k:float(v) for k,v in metrics.items()})
    atomic_json(out/'completed.json',row)
    print(f'FINAL {name}: ACC={row["accuracy"]:.4f} F1={row["macro_f1"]:.4f} BACC={row["balanced_accuracy"]:.4f}',flush=True)
    return row


def summarise(root,rows):
    write_csv(root/'fold_results.csv',rows)
    # Average repeated seeds within each fold before reporting between-fold SD.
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
        s=dict(scenario=scenario,interval=rr[0]['interval'],config=name,completed_runs=len(rr),completed_folds=len(ff),**config(name))
        for m in METRICS:
            v=np.array([np.mean([r[m] for r in fr]) for fr in ff.values()]); scale=100 if m in METRICS[:3] else 1
            s[m+'_mean']=float(v.mean()*scale); s[m+'_sd']=float(v.std(ddof=1)*scale) if len(v)>1 else ''
        pp=[p for p in paired if p['scenario']==scenario and p['config']==name]
        for m in METRICS[:3]:
            k='delta_'+m+'_pp'; pf={}
            for p in pp: pf.setdefault(p['fold'],[]).append(p[k])
            s[k]=float(np.mean([np.mean(v) for v in pf.values()])) if pf else (0. if name=='full' else '')
        s['paired_runs']=len(pp) if name!='full' else len(rr)
        summary.append(s)
    write_csv(root/'summary.csv',summary)
    lines=['Descriptive sensitivity results; metrics in percent, differences in percentage points.', 'SD across fold means (seeds averaged within fold); no significance claims.', 'Partial runs are included: check completed_runs before publication.', 'scenario | config | ACC mean ± SD | Macro-F1 mean ± SD | BACC mean ± SD']
    for s in summary:
        fmt=lambda m: f'{s[m+"_mean"]:.2f} ± {s[m+"_sd"]:.2f}' if s[m+'_sd']!='' else f'{s[m+"_mean"]:.2f} (one fold)'
        lines.append(f'{s["scenario"]} | {s["config"]} | '+ ' | '.join(fmt(m) for m in METRICS[:3]))
    (root/'summary.txt').write_text('\n'.join(lines)+'\n')


def main():
    a=parse_args()
    if min(a.num_epochs,a.num_repeats,a.batch_size,a.seq_len,a.feature_dim,a.local_window_size)<=0: raise ValueError('Positive sizes required')
    if a.sfreq<=0 or a.local_window_size>a.seq_len: raise ValueError('Invalid FFT settings')
    for key in ['configs','folds','car_drone_ind']:
        if len(set(getattr(a,key)))!=len(getattr(a,key)): raise ValueError(f'Duplicate {key}')
    for name in a.configs:
        c=config(name)
        if a.seq_len%c['num_windows'] or not 1<=c['graph_topk']<=a.feature_dim: raise ValueError(f'Invalid configuration {name}')
        print(name,c)
    print('Total training runs:',len(a.configs)*len(a.folds)*len(a.car_drone_ind)*a.num_repeats)
    print(f'EEG sampling frequency {a.sfreq} Hz; segment duration {a.seq_len/a.sfreq:g} s; bands {bands_for(a.sfreq)}; FFT length {a.local_window_size} samples (fixed across W sweep).')
    if a.dry_run: return
    device=torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    if device.type=='cuda' and (not torch.cuda.is_available() or (device.index or 0)>=torch.cuda.device_count()): raise ValueError(f'Unavailable GPU {device}')
    if not Path(a.mat_file).is_file(): raise FileNotFoundError(a.mat_file)
    root=Path(a.output_dir); root.mkdir(parents=True,exist_ok=True)
    settings={k:v for k,v in vars(a).items() if k not in ('resume','dry_run')}
    settings.update(defaults=DEFAULTS,sweeps=SWEEPS,model_selection='final_epoch',resolved_device=str(device))
    # Hash source files and MAT dataset to guard against accidental resume with different inputs.
    import importlib.util
    for mod in ('EEGEvoDualGraphGRU','dataloader_5folds'):
        spec=importlib.util.find_spec(mod)
        if spec is None or not spec.origin: raise ImportError(f'Missing {mod}.py')
        settings[mod+'_sha256']=hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest()
    with open(a.mat_file,'rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    settings['mat_sha256']=h.hexdigest()
    manifest=root/'run_config.json'
    settings=json.loads(json.dumps(settings))
    if manifest.exists():
        if not a.resume: raise FileExistsError('Output already exists; use --resume or another directory')
        if json.loads(manifest.read_text())!=settings: raise ValueError('Resume settings differ; use original options or new directory')
    else: atomic_json(manifest,settings)
    rows=[]
    for scenario in a.car_drone_ind:
        for name in a.configs:
            for repeat in range(1,a.num_repeats+1):
                for fold in a.folds:
                    out=root/f'scenario_{scenario}'/name/f'repeat_{repeat}_fold_{fold}'; out.mkdir(parents=True,exist_ok=True)
                    done=out/'completed.json'
                    if done.exists(): r=json.loads(done.read_text()); print('Resume: skipping',out)
                    else: r=run(a,name,scenario,repeat,fold,out,device)
                    rows.append(r); summarise(root,rows)
    print((root/'summary.txt').read_text()); print('Results:',root.resolve())


if __name__=='__main__': main()

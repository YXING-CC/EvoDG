"""EvoDG loss-weight sensitivity, gradient alignment and graph evolution.
Place alongside EEGEvoDualGraphGRU.py, dataloader_5folds_validation.py
and training_utils_validation.py. Select by validation accuracy; test once.
Epoch-level resume preserves optimiser, scheduler, RNG and all diagnostics.
Run --help. Use separate output directories for different datasets/intervals.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix


DEFAULTS = dict(num_windows=10, graph_topk=8, residual_scale=.5,
                residual_weight=.02, geom_weight=.05, geo_mode='full',
                graph_temperature=.7, graph_geom_mix=.2, aux_weight=.30,
                smooth_weight=.10, shared_weight=.10)
SWEEPS = {
    'aux0': ('aux_weight', 0.), 'aux06': ('aux_weight', .6),
    'smooth0': ('smooth_weight', 0.), 'smooth02': ('smooth_weight', .2),
    'shared0': ('shared_weight', 0.), 'shared02': ('shared_weight', .2),
    'res0': ('residual_weight', 0.), 'res010': ('residual_weight', .10),
    'geo0': ('geom_weight', 0.), 'geo010': ('geom_weight', .10),
}
CORE = ['full', *SWEEPS]
LOSS_KEYS = dict(main='loss_fused', temporal='loss_temp', spectral='loss_freq',
    smooth='graph_smooth', shared='graph_shared', residual='graph_residual', geometry='loss_geo_selected')
WEIGHT_KEYS = dict(temporal='aux_weight', spectral='aux_weight', smooth='smooth_weight',
    shared='shared_weight', residual='residual_weight', geometry='geom_weight')
GRAPH_KEYS = dict(shared='A_shared', temporal='A_temp', spectral='A_freq')
METRICS = ['accuracy', 'macro_f1', 'balanced_accuracy', 'residual_abs', 'residual_rms',
           'residual_bound_fraction', 'geo_shared', 'geo_temp', 'geo_freq',
           'geo_full', 'graph_smooth', 'graph_shared', 'graph_residual',
           'degree_shared', 'degree_temp', 'degree_freq'] + ['variation_'+k for k in GRAPH_KEYS] + ['initial_drift_'+k for k in GRAPH_KEYS] + ['topk_jaccard_'+k for k in GRAPH_KEYS] + ['alpha_mean','alpha_sd','alpha_within_sample_sd']


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mat-file', default='Data/spilit_full_loop.mat')
    p.add_argument('--output-dir', default='results/evodg_loss_analysis_validation')
    p.add_argument('--car-drone-ind', type=int, nargs='+', choices=[1,2], default=[1])
    p.add_argument('--interval', default='unspecified', help='Label for this MAT file, e.g. 0-4s; does not select data.')
    p.add_argument('--configs', nargs='+', choices=['full', *SWEEPS], default=CORE)
    p.add_argument('--folds', type=int, nargs='+', default=[1,2,3,4,5], choices=range(1,6), help='One-based fold IDs')
    p.add_argument('--num-repeats', type=int, default=3)
    p.add_argument('--num-epochs', type=int, default=50)
    p.add_argument('--base-seed', type=int, default=42)
    p.add_argument('--device', default='auto')
    p.add_argument('--sfreq', type=int, choices=[50,100], default=50, help='Verify actual processed EEG sampling rate')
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
    p.add_argument('--val-fraction', type=float, default=.2)
    p.add_argument('--boundary-json', default=None)
    p.add_argument('--gap', type=int, default=0)
    p.add_argument('--audit-only', action='store_true')
    p.add_argument('--resume', action='store_true', help='Skip completed folds and recover incomplete folds from last committed epoch')
    p.add_argument('--dry-run', action='store_true', help='Print planned sweep without importing model/data')
    p.add_argument('--gradient-every', type=int, default=5, help='Inspect first batch at epoch 1, every N epochs, and last epoch; 0 disables')
    p.add_argument('--gradient-batches', type=int, default=1, help='Number of initial batches to inspect on sampled epochs')
    p.add_argument('--gradient-configs', nargs='+', choices=CORE+['all'], default=['full'])
    p.add_argument('--no-plots', action='store_true')
    return p.parse_args()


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
    reg=c['smooth_weight']*terms['graph_smooth']+c['shared_weight']*terms['graph_shared']+c['residual_weight']*terms['graph_residual']+c['geom_weight']*geo
    loss=lf+c['aux_weight']*lt+c['aux_weight']*lfr+reg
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


def weights(c):
    return {k: (1. if k=='main' else c[WEIGHT_KEYS[k]]) for k in LOSS_KEYS}


def loss_stats(loss, terms, c):
    v={k:terms[key] for k,key in LOSS_KEYS.items()}
    return dict(loss=loss, **terms, **{'raw_'+k:x for k,x in v.items()},
        **{'weighted_'+k:x*weights(c)[k] for k,x in v.items()})


def gradient_diagnostics(model, terms, c, epoch, batch_id):
    # Same forward graph as actual optimiser step. autograd.grad does not write .grad.
    # All graph-learner trainable parameters form a common coordinate space.
    params=[p for p in model.graph_learner.parameters() if p.requires_grad]
    if not params: raise ValueError('No trainable graph learner parameters')
    names=list(LOSS_KEYS); vec=[]; connected=[]
    for k in names:
        term=terms[LOSS_KEYS[k]]
        grads=torch.autograd.grad(term,params,retain_graph=True,allow_unused=True) if term.requires_grad else [None]*len(params)
        connected.append(sum(p.numel() for p,g in zip(params,grads) if g is not None))
        vec.append(torch.cat([(torch.zeros_like(p) if g is None else g).detach().reshape(-1).float() for p,g in zip(params,grads)]))
    g=torch.stack(vec); norm=g.norm(dim=1); dot=g@g.T
    den=norm[:,None]*norm[None,:]; valid=(norm[:,None]>1e-12)&(norm[None,:]>1e-12)
    cos=torch.where(valid,(dot/den.clamp_min(1e-24)).clamp(-1,1),torch.full_like(dot,float('nan')))
    w=g.new_tensor([weights(c)[k] for k in names]); total=(w[:,None]*g).sum(0)
    total_norm=total.norm(); sum_norm=(w*norm).sum()
    norm=norm.cpu().numpy(); cos=cos.cpu().numpy(); dot=dot.cpu().numpy()
    if not np.isfinite(norm).all(): raise FloatingPointError('Nonfinite diagnostic gradients')
    rows=[]; magnitudes=[]
    for i,k in enumerate(names):
        magnitudes.append(dict(epoch=epoch,batch=batch_id,term=k,weight=weights(c)[k],
            gradient_norm=float(norm[i]),weighted_gradient_norm=float(norm[i]*weights(c)[k]),
            relative_to_main=float(norm[i]*weights(c)[k]/norm[0]) if norm[0]>1e-12 else '',
            connected_parameters=connected[i],graph_parameters=sum(p.numel() for p in params),
            combined_gradient_norm=float(total_norm),cancellation_ratio=float(total_norm/sum_norm) if sum_norm>1e-12 else ''))
        for j,l in enumerate(names):
            v=float(cos[i,j]); rows.append(dict(epoch=epoch,batch=batch_id,term_i=k,term_j=l,
                cosine=v if np.isfinite(v) else '',dot_product=float(dot[i,j]),
                conflict=int(v<0) if np.isfinite(v) else '',defined=int(np.isfinite(v)),
                both_weighted_active=int(weights(c)[k]>0 and weights(c)[l]>0)))
    return rows,magnitudes


def train_epoch(model,loader,opt,ce,c,a,device,epoch,name):
    model.train(); totals={}; n=0; correct=0; pair_rows=[]; norm_rows=[]; max_norm=0.
    inspect=a.gradient_every>0 and (name in a.gradient_configs or 'all' in a.gradient_configs) and (epoch==1 or epoch%a.gradient_every==0 or epoch==a.num_epochs)
    for batch_id,batch in enumerate(loader,1):
        x,y=batch_to_device(batch,a,device)
        opt.zero_grad(set_to_none=True)
        o=model(x); loss,terms=objective(model,o,y,c,ce)
        if not torch.isfinite(loss): raise FloatingPointError('Non-finite training loss')
        if inspect and batch_id<=a.gradient_batches:
            pr,nr=gradient_diagnostics(model,terms,c,epoch,batch_id); pair_rows.extend(pr); norm_rows.extend(nr)
        loss.backward()
        # clip_grad_norm_ returns the PRE-clipping norm. inf threshold means no clipping.
        gn=nn.utils.clip_grad_norm_(model.parameters(),a.grad_clip if a.grad_clip>0 else float('inf'),error_if_nonfinite=True)
        max_norm=max(max_norm,float(gn)); opt.step(); b=y.numel(); n+=b
        correct+=int((o['fused_logits'].argmax(1)==y).sum())
        add_stats(totals,dict(**loss_stats(loss,terms,c),preclip_gradient_norm=gn,
            clipped=gn.new_tensor(float(a.grad_clip>0 and float(gn)>a.grad_clip))),b)
    if n==0: raise ValueError('Empty training loader')
    return dict(train_accuracy=correct/n,max_preclip_gradient_norm=max_norm,**{k:v/n for k,v in totals.items()}),pair_rows,norm_rows


def evaluate(model,loader,c,a,device,out,ce):
    model.eval(); totals={}; labels=[]; preds=[]; probs=[]; n=0; windows=[]; alphas=[]
    examples={}; graph_sums={}; class_counts={0:0,1:0}; graph_rows=[]; gate=[]
    def hook(module,args,value): gate.append(value.detach().reshape(-1))
    handle=model.graph_learner.state_gate.register_forward_hook(hook)
    try:
        for batch in loader:
            x,y=batch_to_device(batch,a,device); gate.clear(); o=model(x); b=y.numel(); offset=n; n+=b
            yy=y.cpu().numpy(); labels.append(yy); preds.append(o['fused_logits'].argmax(1).cpu().numpy()); probs.append(o['fused_logits'].softmax(1).cpu().numpy())
            loss,terms=objective(model,o,y,c,ce); stats=loss_stats(loss,terms,c)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite test loss')
            dt,df=o['Delta_temp'],o['Delta_freq']; rho=c['residual_scale']
            stats.update(residual_abs=(dt.abs().mean()+df.abs().mean())/2,
                residual_bound_fraction=((dt.abs()>=.95*rho).float().mean()+(df.abs()>=.95*rho).float().mean())/2)
            if len(gate)!=c['num_windows']-1: raise RuntimeError('Unexpected state_gate calls')
            alpha=torch.stack(gate,dim=1).cpu().numpy(); alphas.append(alpha)
            for tag,key in GRAPH_KEYS.items():
                adj=o[key]; eye=torch.eye(adj.size(-1),device=adj.device,dtype=torch.bool)
                stats['degree_'+{'shared':'shared','temporal':'temp','spectral':'freq'}[tag]]=((adj>1e-8)&~eye).sum(-1).float().mean()
                dv=(adj[:,1:]-adj[:,:-1]).square().mean((-1,-2)); drift=(adj-adj[:,:1]).square().mean((-1,-2))
                # Compare fixed-size directed, non-self top-k sets, not all nonzero edges.
                kk=min(c['graph_topk'],adj.size(-1)-1)
                ids=adj.masked_fill(eye,-torch.inf).topk(kk,dim=-1).indices
                mask=torch.zeros_like(adj,dtype=torch.bool).scatter_(-1,ids,True)
                inter=(mask[:,1:]&mask[:,:-1]).sum((-1,-2)); union=(mask[:,1:]|mask[:,:-1]).sum((-1,-2))
                jac=inter.float()/union.clamp_min(1)
                stats['variation_'+tag]=dv.mean(); stats['initial_drift_'+tag]=drift[:,1:].mean(); stats['topk_jaccard_'+tag]=jac.mean()
                av=adj.cpu().numpy(); dv=dv.cpu().numpy(); drift=drift.cpu().numpy(); jac=jac.cpu().numpy()
                for j in range(b):
                    for w in range(adj.size(1)):
                        graph_rows.append(dict(sample_index=offset+j,label=int(yy[j]),graph=tag,window=w+1,
                            variation=float(dv[j,w-1]) if w else '',initial_drift=float(drift[j,w]),topk_jaccard=float(jac[j,w-1]) if w else ''))
                for cls in (0,1):
                    idx=np.flatnonzero(yy==cls)
                    if idx.size:
                        k=f'{tag}_class{cls}'; graph_sums[k]=graph_sums.get(k,0)+av[idx].sum(axis=0,dtype=np.float64)
                        if k not in examples: examples[k]=av[idx[0]].copy(); examples[k+'_sample_index']=np.array(offset+idx[0])
            for cls in (0,1): class_counts[cls]+=int((yy==cls).sum())
            add_stats(totals,stats,b)
    finally: handle.remove()
    if n==0: raise ValueError('Empty test loader')
    y=np.concatenate(labels); pred=np.concatenate(preds); alpha=np.concatenate(alphas)
    if set(y.tolist())!={0,1}: raise ValueError('Both classes required in test fold')
    r={k:v/n for k,v in totals.items()}; r['residual_rms']=np.sqrt(r['graph_residual']/2)
    r.update(alpha_mean=float(alpha.mean()),alpha_sd=float(alpha.std()),alpha_within_sample_sd=float(alpha.std(axis=1).mean()),
        accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,labels=[0,1],average='macro',zero_division=0),balanced_accuracy=balanced_accuracy_score(y,pred))
    gd=out/'graph_evolution'; gd.mkdir(exist_ok=True)
    write_csv(gd/'sample_window_metrics.csv',graph_rows)
    from training_utils_validation import atomic
    atomic(gd/'gate_values.npz',lambda f:np.savez_compressed(f,labels=y,alpha=alpha,windows=np.arange(2,c['num_windows']+1)))
    means={k:v/class_counts[int(k[-1])] for k,v in graph_sums.items()}
    atomic(gd/'adjacency_means_and_examples.npz',lambda f:np.savez_compressed(f,**{'mean_'+k:v for k,v in means.items()},**{'example_'+k:v for k,v in examples.items()}))
    # Aggregate sample-level variation by class and window within this held-out fold.
    groups={}
    for row in graph_rows: groups.setdefault((row['graph'],row['label'],row['window']),[]).append(row)
    for (tag,cls,w),rr in groups.items():
        row=dict(graph=tag,label=cls,window=w,n_samples=len(rr))
        for metric in ('variation','initial_drift','topk_jaccard'):
            vals=[r0[metric] for r0 in rr if r0[metric]!='']; row[metric]=float(np.mean(vals)) if vals else ''
        windows.append(row)
    write_csv(gd/'window_summary.csv',windows)
    write_csv(gd/'gate_by_window.csv',[dict(label=cls,window=w+2,n_samples=int((y==cls).sum()),mean=float(alpha[y==cls,w].mean()),sd=float(alpha[y==cls,w].std())) for cls in (0,1) for w in range(alpha.shape[1])])
    return r,y,pred,np.concatenate(probs)


def write_csv(path,rows):
    if not rows: return
    from training_utils_validation import write_csv as atomic_csv
    atomic_csv(path,rows)


def run(a,name,scenario,repeat,fold,out,device,datasets,info,signature):
    """Run a single fold, recovering only from a committed epoch."""
    from training_utils_validation import (
        seed_all, make_loader, epoch_pass, cpu_state, rng_state, restore_rng,
        save, write_json, atomic,
    )
    c=config(name)
    seed=a.base_seed+1000*(repeat-1)+fold
    cfg=out/'config.json'; latest=out/'latest.pth'; done=out/'completed.json'
    if cfg.exists():
        if json.loads(cfg.read_text())!=signature:
            raise ValueError(f'Configuration changed: {out}; use a new output directory')
        if not a.resume: raise FileExistsError(f'{out} exists; use --resume')
    else:
        if latest.exists() or done.exists():
            raise RuntimeError(f'Checkpoint without configuration: {out}')
        write_json(cfg,signature)
    ld=out/'loss_curves'; gd=out/'gradient_conflicts'
    ld.mkdir(exist_ok=True); gd.mkdir(exist_ok=True)
    if done.exists():
        required=['latest.pth','best.pth','predictions.npz','loss_curves/epoch_history.csv',
                  'graph_evolution/window_summary.csv','graph_evolution/gate_values.npz',
                  'graph_evolution/adjacency_means_and_examples.npz',
                  'graph_evolution/gate_by_window.csv','graph_evolution/sample_window_metrics.csv']
        if any(not (out/p).is_file() for p in required):
            raise RuntimeError(f'Missing completed artifacts: {out}')
        print('Resume: skipping',out,flush=True)
        return json.loads(done.read_text())
    # Identical seed, CPU initialization, AdamW and per-epoch shuffling as
    # train_eeg_evo_dual_graph_validation.py --model EvoDG.
    seed_all(seed)
    model=build_model(a,c,device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.learning_rate,betas=(.9,.999),weight_decay=a.weight_decay)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.num_epochs,eta_min=a.eta_min)
    ce=nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
    history=[]; pairs=[]; norms=[]; best=None; best_acc=-1.; best_epoch=0; first=1
    elapsed=0.; start=time.monotonic()

    def validation_loss(m,o,y):
        loss,terms=objective(m,o,y,c,ce)
        stats={k:float(v.detach()) for k,v in loss_stats(loss,terms,c).items()}
        return loss,stats

    def persist_reports():
        write_csv(ld/'epoch_history.csv',history)
        write_csv(out/'epoch_history.csv',history)
        write_csv(gd/'pairwise_gradients.csv',pairs)
        write_csv(gd/'gradient_magnitudes.csv',norms)
        if best is not None:
            save(out/'best.pth',dict(model=best,epoch=best_epoch,val_acc=best_acc))

    if latest.exists():
        # Only load our own trusted checkpoints.
        state=torch.load(latest,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        sch.load_state_dict(state['scheduler'])
        history=state['history']; pairs=state['pairs']; norms=state['norms']
        first=state['epoch']+1; best=state['best']; best_acc=state['best_acc']; best_epoch=state['best_epoch']
        elapsed=state['elapsed_seconds']; restore_rng(state['rng']); del state
        persist_reports()
        print(f'Resume: {out}, epoch {first}',flush=True)

    for epoch in range(first,a.num_epochs+1):
        train=make_loader(datasets['train'],a.batch_size,True,seed+epoch*100000)
        val=make_loader(datasets['val'],a.batch_size,False)
        stats,pr,nr=train_epoch(model,train,opt,ce,c,a,device,epoch,name)
        pairs.extend(pr); norms.extend(nr)
        va,*_=epoch_pass(model,val,device,lambda m,x:m(x),validation_loss)
        lr=opt.param_groups[0]['lr']; sch.step()
        if va['acc']>best_acc:  # earlier epoch wins on tied validation accuracy
            best_acc=va['acc']; best_epoch=epoch; best=cpu_state(model)
        history.append(dict(epoch=epoch,learning_rate=lr,best_epoch=best_epoch,
                            best_val_acc=best_acc,**stats,**{'val_'+k:v for k,v in va.items()}))
        # The atomic checkpoint is the source of truth. Rewrite CSVs on resume.
        save(latest,dict(epoch=epoch,model=cpu_state(model),optimizer=opt.state_dict(),
                         scheduler=sch.state_dict(),best=best,best_acc=best_acc,
                         best_epoch=best_epoch,history=history,pairs=pairs,norms=norms,
                         elapsed_seconds=elapsed+time.monotonic()-start,rng=rng_state()))
        persist_reports()
        print(f'{name} scenario={scenario} repeat={repeat} fold={fold} epoch={epoch}/{a.num_epochs} '
              f'loss={stats["loss"]:.5f} train_acc={stats["train_accuracy"]:.4f} '
              f'val_acc={va["acc"]:.4f} best_val={best_acc:.4f} (epoch {best_epoch})',flush=True)

    # The outer test is first forwarded only here. Graph diagnostics and
    # classification predictions use the very same selected checkpoint/pass.
    if best is None: raise RuntimeError('No validation checkpoint')
    model.load_state_dict(best); persist_reports()
    test=make_loader(datasets['test'],a.batch_size,False)
    with torch.no_grad():
        results,y,pred,probs=evaluate(model,test,c,a,device,out,ce)
    cm=confusion_matrix(y,pred,labels=[0,1])
    atomic(out/'predictions.npz',lambda f:np.savez_compressed(f,labels=y,predictions=pred,
        y_true=y,y_pred=pred,probabilities=probs,confusion_matrix=cm))
    row=dict(config=name,scenario=scenario,interval=a.interval,repeat=repeat,fold=fold,seed=seed,
             epoch=best_epoch,best_epoch=best_epoch,best_val_acc=best_acc,
             trained_epochs=a.num_epochs,n_train=len(datasets['train']),n_val=len(datasets['val']),
             n_test=len(y),tn=int(cm[0,0]),fp=int(cm[0,1]),fn=int(cm[1,0]),tp=int(cm[1,1]),
             parameters=sum(p.numel() for p in model.parameters()),
             elapsed_seconds=elapsed+time.monotonic()-start,**c,**{k:float(v) for k,v in results.items()})
    write_json(done,row)
    print(f'TEST {name}: ACC={row["accuracy"]:.4f} F1={row["macro_f1"]:.4f} '
          f'BACC={row["balanced_accuracy"]:.4f} selected_epoch={best_epoch}',flush=True)
    return row


def summarise(root,rows,repeats):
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
        s=dict(scenario=scenario,interval=rr[0]['interval'],config=name,completed_runs=len(rr),expected_runs=5*repeats,complete=len(rr)==5*repeats,completed_folds=len(ff),**config(name))
        for m in METRICS:
            v=np.array([np.mean([r[m] for r in fr]) for fr in ff.values()]); scale=100 if m in METRICS[:3] else 1
            s[m+'_mean']=float(v.mean()*scale); s[m+'_sd']=float(v.std(ddof=0)*scale) if len(v)>1 else ''; s[m+'_sample_sd']=float(v.std(ddof=1)*scale) if len(v)>1 else ''
        pp=[p for p in paired if p['scenario']==scenario and p['config']==name]
        for m in METRICS[:3]:
            k='delta_'+m+'_pp'; pf={}
            for p in pp: pf.setdefault(p['fold'],[]).append(p[k])
            s[k]=float(np.mean([np.mean(v) for v in pf.values()])) if pf else (0. if name=='full' else '')
        s['paired_runs']=len(pp) if name!='full' else len(rr)
        summary.append(s)
    write_csv(root/'summary.csv',summary)
    lines=['Descriptive sensitivity results; metrics in percent, differences in percentage points.', 'Gradient diagnostics concern graph-learner parameters only, not the whole network.', 'Graph evolution diagnostics use the best validation checkpoint on the held-out fold.', 'Population SD across fold means (seeds averaged within fold); no significance claims.', 'Partial runs are included: check completed_runs before publication.', 'scenario | config | ACC mean ± SD | Macro-F1 mean ± SD | BACC mean ± SD']
    for s in summary:
        fmt=lambda m: f'{s[m+"_mean"]:.2f} ± {s[m+"_sd"]:.2f}' if s[m+'_sd']!='' else f'{s[m+"_mean"]:.2f} (one fold)'
        lines.append(f'{s["scenario"]} | {s["config"]} | '+ ' | '.join(fmt(m) for m in METRICS[:3]))
    from training_utils_validation import atomic
    atomic(root/'summary.txt',lambda f:f.write(('\n'.join(lines)+'\n').encode()))


def read_csv(path):
    if not path.exists(): return []
    with path.open(newline='') as f: return list(csv.DictReader(f))


def grouped_fold_stats(rows, keys, fields):
    # Equal weight to repeats within fold, then equal weight to folds.
    groups={}
    for r in rows: groups.setdefault(tuple(r[k] for k in keys),{}).setdefault(r['fold'],{}).setdefault(r['repeat'],[]).append(r)
    output=[]
    for group,folds in groups.items():
        row=dict(zip(keys,group)); row['completed_folds']=len(folds)
        for field in fields:
            vals=[]
            for repeats in folds.values():
                repmeans=[]
                for rr in repeats.values():
                    x=[float(r[field]) for r in rr if r.get(field,'')!='' and np.isfinite(float(r[field]))]
                    if x: repmeans.append(np.mean(x))
                if repmeans: vals.append(np.mean(repmeans))
            row[field+'_mean']=float(np.mean(vals)) if vals else ''
            row[field+'_sd']=float(np.std(vals,ddof=0)) if len(vals)>1 else ''
            row[field+'_defined_folds']=len(vals)
        output.append(row)
    return output


def aggregate_diagnostics(root,rows,no_plots):
    for scenario in sorted({r['scenario'] for r in rows}):
        sr=root/f'scenario_{scenario}'; rr=[r for r in rows if r['scenario']==scenario]
        for name in sorted({r['config'] for r in rr}):
            cr=sr/name; selected=[r for r in rr if r['config']==name]
            collections={k:[] for k in ('loss','pairs','norms','graphs','gates')}
            paths=dict(loss='loss_curves/epoch_history.csv',pairs='gradient_conflicts/pairwise_gradients.csv',norms='gradient_conflicts/gradient_magnitudes.csv',graphs='graph_evolution/window_summary.csv',gates='graph_evolution/gate_by_window.csv')
            for r in selected:
                run=cr/f"repeat_{r['repeat']}_fold_{r['fold']}"
                for k,path in paths.items():
                    collections[k].extend(dict(row,fold=r['fold'],repeat=r['repeat']) for row in read_csv(run/path))
            for d in ('loss_curves','gradient_conflicts','graph_evolution'): (cr/d).mkdir(exist_ok=True)
            lf=['loss','train_accuracy','val_loss','val_acc','val_macro_f1','val_bacc','preclip_gradient_norm','max_preclip_gradient_norm','clipped']+[prefix+k for prefix in ('raw_','weighted_','val_raw_','val_weighted_') for k in LOSS_KEYS]
            ls=grouped_fold_stats(collections['loss'],['epoch'],lf)
            ps=grouped_fold_stats(collections['pairs'],['term_i','term_j'],['cosine','conflict','defined','dot_product'])
            ns=grouped_fold_stats(collections['norms'],['term'],['gradient_norm','weighted_gradient_norm','relative_to_main','cancellation_ratio'])
            gs=grouped_fold_stats(collections['graphs'],['graph','label','window'],['variation','initial_drift','topk_jaccard'])
            gates=grouped_fold_stats(collections['gates'],['label','window'],['mean','sd'])
            write_csv(cr/'loss_curves'/'summary.csv',ls); write_csv(cr/'gradient_conflicts'/'cosine_summary.csv',ps)
            write_csv(cr/'gradient_conflicts'/'magnitude_summary.csv',ns); write_csv(cr/'graph_evolution'/'window_summary.csv',gs)
            write_csv(cr/'graph_evolution'/'gate_summary.csv',gates)
            write_csv(cr/'fold_results.csv',selected)
            if not no_plots: plots(cr,ls,ps,ns,gs,gates,selected)
        sd=sr/'weight_sensitivity'; sd.mkdir(exist_ok=True)
        write_csv(sd/'fold_results.csv',rr)
        write_csv(sd/'summary.csv',[r for r in read_csv(root/'summary.csv') if int(r['scenario'])==scenario])
        write_csv(sd/'paired_differences.csv',[r for r in read_csv(root/'paired_differences.csv') if int(r['scenario'])==scenario])


def plots(cr,ls,ps,ns,gs,gates,selected):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def save(fig,path):
        fig.tight_layout(); fig.savefig(path,dpi=220); plt.close(fig)
    def curves(rows,xkey,series,path,ylabel):
        fig,ax=plt.subplots(figsize=(7,4));
        for label,field,rr in series:
            rr=sorted([r for r in rr if r.get(field+'_mean','')!=''],key=lambda r:int(r[xkey]))
            if not rr: continue
            x=np.array([int(r[xkey]) for r in rr]); y=np.array([float(r[field+'_mean']) for r in rr]); sd=np.array([float(r[field+'_sd']) if r[field+'_sd']!='' else np.nan for r in rr]);
            line,=ax.plot(x,y,label=label); ax.fill_between(x,y-sd,y+sd,alpha=.15,color=line.get_color())
        ax.set(xlabel=xkey.capitalize(),ylabel=ylabel); ax.legend(fontsize=8); save(fig,path)
    for group,names in [('classification',['main','temporal','spectral']),('regularisation',['smooth','shared','residual','geometry'])]:
        for prefix in ('raw_','weighted_'):
            curves(ls,'epoch',[(k,prefix+k,ls) for k in names],cr/'loss_curves'/f'{prefix}{group}.png','Loss')
    curves(ls,'epoch',[('Training','loss',ls),('Validation','val_loss',ls)],cr/'loss_curves'/'total.png','Loss')
    curves(ls,'epoch',[('Training','train_accuracy',ls),('Validation','val_acc',ls)],cr/'loss_curves'/'accuracy.png','Accuracy')
    for group,names in [('classification',['main','temporal','spectral']),('regularisation',['smooth','shared','residual','geometry'])]:
        for prefix in ('val_raw_','val_weighted_'):
            curves(ls,'epoch',[(k,prefix+k,ls) for k in names],cr/'loss_curves'/f'{prefix}{group}.png','Validation loss')
    curves(ls,'epoch',[('Pre-clip norm','preclip_gradient_norm',ls)],cr/'loss_curves'/'gradient_norm.png','Gradient L2 norm')
    if ps:
        names=list(LOSS_KEYS)
        for field,title,lo,hi in [('cosine','Graph-learner gradient cosine similarity',-1,1),('conflict','Conflict fraction (defined pairs)',0,1)]:
            mat=np.full((7,7),np.nan)
            for r in ps:
                if r[field+'_mean']!='': mat[names.index(r['term_i']),names.index(r['term_j'])]=float(r[field+'_mean'])
            fig,ax=plt.subplots(figsize=(7,6)); im=ax.imshow(mat,vmin=lo,vmax=hi,cmap='coolwarm' if lo<0 else 'viridis'); ax.set_xticks(range(7),names,rotation=45,ha='right'); ax.set_yticks(range(7),names); ax.set_title(title)
            for i in range(7):
                for j in range(7): ax.text(j,i,f'{mat[i,j]:.2f}' if np.isfinite(mat[i,j]) else 'NA',ha='center',va='center',fontsize=8)
            fig.colorbar(im,ax=ax); save(fig,cr/'gradient_conflicts'/f'{field}.png')
    if ns:
        fig,ax=plt.subplots(figsize=(7,4)); valid=[r for r in ns if r['relative_to_main_mean']!='']; ax.bar([r['term'] for r in valid],[r['relative_to_main_mean'] for r in valid]); ax.tick_params(axis='x',rotation=35); ax.set_ylabel('Weighted norm / main norm'); save(fig,cr/'gradient_conflicts'/'relative_magnitude.png')
    for m in ('variation','initial_drift','topk_jaccard'):
        curves(gs,'window',[(f'{tag} class {cls}',m,[r for r in gs if r['graph']==tag and int(r['label'])==cls]) for tag in GRAPH_KEYS for cls in (0,1)],cr/'graph_evolution'/f'{m}.png',m)
    curves(gates,'window',[(f'Class {cls}','mean',[r for r in gates if int(r['label'])==cls]) for cls in (0,1)],cr/'graph_evolution'/'gate.png','Evolution coefficient')
    # Predetermined first completed fold/repeat, first sample per class; no cherry-picking.
    r=min(selected,key=lambda r:(r['fold'],r['repeat'])); path=cr/f"repeat_{r['repeat']}_fold_{r['fold']}"/'graph_evolution'/'adjacency_means_and_examples.npz'
    with np.load(path) as z:
        for cls in (0,1):
            for kind in ('example','mean'):
                arrays=[z[f'{kind}_{tag}_class{cls}'] for tag in GRAPH_KEYS]; w=arrays[0].shape[0]; idx=[0,w//2,w-1]; vmax=max(float(a0.max()) for a0 in arrays)
                fig,axes=plt.subplots(3,3,figsize=(8,7))
                for i,(tag,arr) in enumerate(zip(GRAPH_KEYS,arrays)):
                    for j,k in enumerate(idx):
                        im=axes[i,j].imshow(arr[k],vmin=0,vmax=vmax,cmap='viridis'); axes[i,j].set_title(f'{tag}, W{k+1}',fontsize=9); axes[i,j].set_xticks([]); axes[i,j].set_yticks([])
                fig.suptitle(f'{kind}, class {cls}, fold {r["fold"]}, repeat {r["repeat"]}'); fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.7); fig.savefig(cr/'graph_evolution'/f'{kind}_class{cls}.png',dpi=220,bbox_inches='tight'); plt.close(fig)


def main():
    a=parse_args()
    if a.gradient_every<0 or a.gradient_batches<1: raise ValueError('Invalid gradient diagnostic settings')
    if min(a.num_epochs,a.num_repeats,a.batch_size,a.seq_len,a.feature_dim,a.local_window_size)<=0: raise ValueError('Positive sizes required')
    if (a.seq_len,a.feature_dim)!=(100,19): raise ValueError('Shared loader expects 100 x 19 EEG')
    if a.local_window_size>a.seq_len or not 0<a.val_fraction<1 or a.gap<0: raise ValueError('Invalid FFT/split settings')
    if a.grad_clip<=0: raise ValueError('Positive gradient clip required to match the common protocol')
    for key in ['configs','folds','car_drone_ind']:
        if len(set(getattr(a,key)))!=len(getattr(a,key)): raise ValueError(f'Duplicate {key}')
    for name in a.configs:
        c=config(name)
        if a.seq_len%c['num_windows'] or not 1<=c['graph_topk']<=a.feature_dim: raise ValueError(f'Invalid configuration {name}')
        print(name,c)
    print('Total training runs:',len(a.configs)*len(a.folds)*len(a.car_drone_ind)*a.num_repeats)
    print(f'EEG sampling frequency {a.sfreq} Hz; segment duration {a.seq_len/a.sfreq:g} s; bands {bands_for(a.sfreq)}; FFT {a.local_window_size} samples.')
    print(f'Validation fraction={a.val_fraction}; epochs={a.num_epochs}; repeats={a.num_repeats}; best validation accuracy, earliest tie; test once.')
    if a.dry_run: return
    global torch, nn
    import torch
    from torch import nn
    from training_utils_validation import sha, write_json
    from dataloader_5folds_validation import split_fold
    import importlib.util
    device=torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    if device.type=='cuda':
        if not torch.cuda.is_available() or (device.index or 0)>=torch.cuda.device_count(): raise ValueError(f'Unavailable GPU {device}')
        torch.cuda.set_device(device)
    if not Path(a.mat_file).is_file(): raise FileNotFoundError(a.mat_file)
    a.mat_file=str(Path(a.mat_file).resolve())
    root=Path(a.output_dir)/Path(a.mat_file).stem
    root.mkdir(parents=True,exist_ok=True)
    datahash=sha(a.mat_file)
    # Scheduling flags are not part of the training protocol, so completed
    # runs can be extended by selecting further configurations/folds.
    excluded=('resume','dry_run','configs','no_plots','audit_only','folds','car_drone_ind','output_dir','boundary_json')
    settings={k:v for k,v in vars(a).items() if k not in excluded}
    settings.update(defaults=DEFAULTS,sweeps=SWEEPS,model_selection='best_validation_accuracy_earliest_tie',
                    seed_schedule='base_seed+1000*(repeat-1)+fold',
                    sampler_schedule='seed+epoch*100000',resolved_device=str(device),
                    torch_version=str(torch.__version__),script_sha256=sha(__file__),mat_sha256=datahash)
    for mod in ('EEGEvoDualGraphGRU','dataloader_5folds_validation','training_utils_validation'):
        spec=importlib.util.find_spec(mod)
        if spec is None or not spec.origin: raise ImportError(f'Missing {mod}.py')
        settings[mod+'_sha256']=sha(spec.origin)
    settings=json.loads(json.dumps(settings))
    manifest=root/'run_config.json'
    if manifest.exists():
        if json.loads(manifest.read_text())!=settings: raise ValueError('Experiment settings differ; use original options or new output directory')
        if not a.resume and not a.audit_only: raise FileExistsError('Output already exists; use --resume')
    elif not a.audit_only: write_json(manifest,settings)

    # Audit ALL selected folds before any training. Keep identical split record
    # to the main and ablation trainers. Never infer participants from rows.
    partitions={}
    for scenario in a.car_drone_ind:
        for fold in a.folds:
            datasets,info=split_fold(a.mat_file,fold,scenario,a.val_fraction,a.boundary_json,a.gap)
            info['mat_sha256']=datahash
            audit=root/f'scenario_{scenario}'/'partitions'/f'fold_{fold}.json'
            if audit.exists() and json.loads(audit.read_text())!=info: raise ValueError(f'Partition mismatch: {audit}')
            write_json(audit,info)
            partitions[(scenario,fold)]=info
            print('Split',scenario,fold,info['class_counts'],flush=True)
            del datasets
    if a.audit_only: return

    def collect():
        return [json.loads(f.read_text()) for f in sorted(root.glob('scenario_*/*/repeat_*_fold_*/completed.json'))]

    try:
        for scenario in a.car_drone_ind:
            for fold in a.folds:
                datasets,info=split_fold(a.mat_file,fold,scenario,a.val_fraction,a.boundary_json,a.gap)
                info['mat_sha256']=datahash
                if info!=partitions[(scenario,fold)]: raise ValueError('Partition changed after audit')
                for name in a.configs:
                    for repeat in range(1,a.num_repeats+1):
                        out=root/f'scenario_{scenario}'/name/f'repeat_{repeat}_fold_{fold}'
                        out.mkdir(parents=True,exist_ok=True)
                        signature=dict(settings=settings,config=config(name),scenario=scenario,repeat=repeat,
                                       fold=fold,seed=a.base_seed+1000*(repeat-1)+fold,split=info)
                        run(a,name,scenario,repeat,fold,out,device,datasets,info,signature)
                        summarise(root,collect(),a.num_repeats)
                        if device.type=='cuda': torch.cuda.empty_cache()
                del datasets
    except BaseException:
        # Fold results and epoch checkpoints are already durable. Rebuild CSV
        # summaries from committed outputs, without masking the training error.
        try:
            rows=collect()
            if rows:
                summarise(root,rows,a.num_repeats)
                aggregate_diagnostics(root,rows,True)
        except Exception as report_error:
            print('Partial report warning:',report_error,flush=True)
        raise
    rows=collect()
    summarise(root,rows,a.num_repeats)
    aggregate_diagnostics(root,rows,a.no_plots)
    print((root/'summary.txt').read_text()); print('Results:',root.resolve())


if __name__=='__main__': main()

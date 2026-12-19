"""Common validation-only checkpoint selection and atomic epoch recovery."""
import argparse, csv, hashlib, json, os, random, time, inspect
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix
from dataloader_5folds_validation import split_fold, make_loader


def parser(description, output):
    p=argparse.ArgumentParser(description=description)
    p.add_argument('--mat-file',default='Data/spilit_full_loop.mat')
    p.add_argument('--car-drone-ind',type=int,nargs='+',choices=[1,2],default=[1])
    p.add_argument('--folds',type=int,nargs='+',choices=range(1,6),default=list(range(1,6)))
    p.add_argument('--num-repeats',type=int,default=3)
    p.add_argument('--num-epochs',type=int,default=50)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--base-seed',type=int,default=42)
    p.add_argument('--sfreq',type=int,choices=[50,100],default=50)
    p.add_argument('--val-fraction',type=float,default=.2)
    p.add_argument('--boundary-json',default=None)
    p.add_argument('--gap',type=int,default=0,help='Discard rows immediately before validation boundary; not a subject guarantee')
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output-dir',default=output)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--learning-rate',type=float,default=.001)
    p.add_argument('--interval',default='unspecified',help='Label only, not data selection')
    p.add_argument('--audit-only',action='store_true')
    return p


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def atomic(path,writer):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:
        writer(f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def write_json(path,obj): atomic(path,lambda f:f.write(json.dumps(obj,indent=2,allow_nan=False).encode()))
def save(path,obj): atomic(path,lambda f:torch.save(obj,f))
def write_csv(path,rows):
    if not rows:return
    import io
    keys=list(dict.fromkeys(k for r in rows for k in r))
    s=io.StringIO(); w=csv.DictWriter(s,fieldnames=keys); w.writeheader(); w.writerows(rows)
    atomic(path,lambda f:f.write(s.getvalue().encode()))


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True


def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(s):
    random.setstate(s['python']); np.random.set_state(s['numpy']); torch.set_rng_state(s['torch'])
    if s['cuda'] is not None:torch.cuda.set_rng_state_all(s['cuda'])


def cpu_state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def metrics(y,p):
    return dict(acc=float(accuracy_score(y,p)),macro_f1=float(f1_score(y,p,labels=[0,1],average='macro',zero_division=0)),bacc=float(balanced_accuracy_score(y,p)))


def epoch_pass(model,loader,device,forward,loss_fn,optimizer=None,clip=None):
    model.train(optimizer is not None); sums={}; ys=[]; ps=[]; probs=[]; n=0
    with torch.set_grad_enabled(optimizer is not None):
        for x,y in loader:
            x=x.to(device); y=y.to(device)
            if optimizer is not None:optimizer.zero_grad(set_to_none=True)
            out=forward(model,x); logits=out['fused_logits'] if isinstance(out,dict) else out
            if logits.shape != (len(y),2):raise ValueError(f'Invalid logits {logits.shape}')
            loss,stats=loss_fn(model,out,y)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            if optimizer is not None:
                loss.backward()
                if clip is not None:torch.nn.utils.clip_grad_norm_(model.parameters(),clip,error_if_nonfinite=True)
                optimizer.step()
            for k,v in {'loss':loss.item(),**stats}.items():sums[k]=sums.get(k,0)+float(v)*len(y)
            ys.extend(y.cpu().tolist()); ps.extend(logits.detach().argmax(1).cpu().tolist()); probs.extend(logits.detach().softmax(1).cpu().tolist()); n+=len(y)
    return {**{k:v/n for k,v in sums.items()},**metrics(ys,ps)},np.asarray(ys),np.asarray(ps),np.asarray(probs)


def summaries(root,expected_repeats,expected_folds):
    rows=[json.loads(p.read_text()) for p in sorted(root.glob('repeat_*/fold_*/completed.json'))]
    write_csv(root/'fold_results.csv',rows)
    reps=[]
    for rep in sorted({r['repeat'] for r in rows}):
        rr=[r for r in rows if r['repeat']==rep]; rec=dict(repeat=rep,completed_folds=len(rr))
        for k in ('acc','macro_f1','bacc'):
            rec[k+'_mean']=float(np.mean([r[k] for r in rr])); rec[k+'_sd']=float(np.std([r[k] for r in rr],ddof=0))
        reps.append(rec)
    write_csv(root/'repeat_summary.csv',reps)
    out=dict(completed_runs=len(rows),expected_runs=expected_repeats*expected_folds,complete=len(rows)==expected_repeats*expected_folds)
    for k in ('acc','macro_f1','bacc'):
        if rows:
            out[k+'_mean']=float(np.mean([r[k] for r in rows])); out[k+'_sd']=float(np.std([r[k] for r in rows],ddof=0))
            fm=[np.mean([r[k] for r in rows if r['fold']==f]) for f in sorted({r['fold'] for r in rows})]
            out[k+'_fold_mean_sd']=float(np.std(fm,ddof=0))
    write_json(root/'summary.json',out); write_csv(root/'summary.csv',[out]); print(root, out,flush=True)


def run(args,model_names,factory,forward,loss_fn,optimizer_factory,clip=None):
    if args.num_repeats<1 or args.num_epochs<1 or args.batch_size<1:raise ValueError('Positive repeats/epochs/batch required')
    if len(set(args.folds))!=len(args.folds) or len(set(args.car_drone_ind))!=len(args.car_drone_ind):raise ValueError('Duplicate folds/scenarios')
    datahash=sha(args.mat_file)
    base=Path(args.output_dir)/Path(args.mat_file).stem
    code={str(Path(p).name):sha(p) for p in [__file__,inspect.getfile(split_fold),inspect.getfile(factory)]}
    device=torch.device(args.device)
    if device.type=='cuda':torch.cuda.set_device(device)
    for scenario in args.car_drone_ind:
        for fold in args.folds:
            datasets,info=split_fold(args.mat_file,fold,scenario,args.val_fraction,args.boundary_json,args.gap)
            audit=base/f'scenario_{scenario}'/'partitions'/f'fold_{fold}.json'
            info['mat_sha256']=datahash
            if audit.exists() and json.loads(audit.read_text())!=info:raise ValueError(f'Partition mismatch: {audit}')
            write_json(audit,info); print('Split',scenario,fold,info['class_counts'],flush=True)
            if args.audit_only:continue
            for name in model_names:
                root=base/f'scenario_{scenario}'/name
                for rep in range(1,args.num_repeats+1):
                    dest=root/f'repeat_{rep}'/f'fold_{fold}'
                    seed=args.base_seed+1000*(rep-1)+fold
                    seed_all(seed); model=factory(name,args).to(device)
                    opt,sched=optimizer_factory(model,args)
                    source=inspect.getfile(type(model))
                    config={k:v for k,v in vars(args).items() if k not in ('resume','audit_only','output_dir','folds','car_drone_ind','models','model','mat_file','boundary_json')}
                    signature=dict(config=config,model=name,scenario=scenario,fold=fold,repeat=rep,seed=seed,data_sha256=datahash,split=info,code=code,model_source_sha256=sha(source),torch_version=str(torch.__version__))
                    cfg=dest/'config.json'; latest=dest/'latest.pth'; done=dest/'completed.json'
                    if cfg.exists():
                        if json.loads(cfg.read_text())!=signature:raise ValueError(f'Configuration changed: {dest}; use new output directory')
                        if not args.resume:raise FileExistsError(f'{dest} exists; use --resume')
                    else:write_json(cfg,signature)
                    if done.exists():
                        if not all((dest/f).exists() for f in ['best.pth','predictions.npz','latest.pth']):raise RuntimeError(f'Missing completed artifacts: {dest}')
                        print('Skip',dest,flush=True); del model,opt,sched; continue
                    history=[]; best_acc=-1.; best_epoch=0; best=None; start=1
                    if latest.exists():
                        # Only load checkpoints created by this script in a trusted directory.
                        state=torch.load(latest,map_location='cpu',weights_only=False)
                        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
                        if sched is not None:sched.load_state_dict(state['scheduler'])
                        history=state['history']; best_acc=state['best_acc']; best_epoch=state['best_epoch']; best=state['best']; start=state['epoch']+1; restore_rng(state['rng']); del state
                        write_csv(dest/'epoch_history.csv',history)
                        print('Resume',dest,'epoch',start,flush=True)
                    for epoch in range(start,args.num_epochs+1):
                        t=time.perf_counter(); train=make_loader(datasets['train'],args.batch_size,True,seed+epoch*100000)
                        val=make_loader(datasets['val'],args.batch_size,False)
                        tr,*_=epoch_pass(model,train,device,lambda m,x:forward(name,m,x),loss_fn,opt,clip)
                        va,*_=epoch_pass(model,val,device,lambda m,x:forward(name,m,x),loss_fn)
                        lr=opt.param_groups[0]['lr']
                        if sched is not None:sched.step()
                        if va['acc']>best_acc:best_acc=va['acc']; best_epoch=epoch; best=cpu_state(model)
                        row=dict(epoch=epoch,lr=lr,best_epoch=best_epoch,seconds=time.perf_counter()-t,**{'train_'+k:v for k,v in tr.items()},**{'val_'+k:v for k,v in va.items()})
                        history.append(row)
                        save(latest,dict(epoch=epoch,model=cpu_state(model),optimizer=opt.state_dict(),scheduler=sched.state_dict() if sched else None,best=best,best_acc=best_acc,best_epoch=best_epoch,history=history,rng=rng_state()))
                        save(dest/'best.pth',dict(model=best,epoch=best_epoch,val_acc=best_acc))
                        write_csv(dest/'epoch_history.csv',history)
                        print(f'{name} scenario={scenario} repeat={rep} fold={fold} epoch={epoch}/{args.num_epochs} train={tr["acc"]:.4f} val={va["acc"]:.4f} best={best_acc:.4f}',flush=True)
                    # test is never forwarded before selection is complete
                    model.load_state_dict(best); save(dest/'best.pth',dict(model=best,epoch=best_epoch,val_acc=best_acc))
                    te,y,p,pr=epoch_pass(model,make_loader(datasets['test'],args.batch_size),device,lambda m,x:forward(name,m,x),loss_fn)
                    cm=confusion_matrix(y,p,labels=[0,1]); atomic(dest/'predictions.npz',lambda f:np.savez_compressed(f,y_true=y,y_pred=p,probabilities=pr,confusion_matrix=cm))
                    row=dict(model=name,scenario=scenario,fold=fold,repeat=rep,seed=seed,best_epoch=best_epoch,best_val_acc=best_acc,**te,tn=int(cm[0,0]),fp=int(cm[0,1]),fn=int(cm[1,0]),tp=int(cm[1,1]))
                    write_json(done,row); print('TEST',row,flush=True)
                    summaries(root,args.num_repeats,len(args.folds)); del model,opt,sched,best
                    if device.type=='cuda':torch.cuda.empty_cache()
                summaries(root,args.num_repeats,len(args.folds))

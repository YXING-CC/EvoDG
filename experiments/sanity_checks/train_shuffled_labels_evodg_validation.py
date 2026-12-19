"""Fixed label-permutation sanity check, with validation-selected checkpoints.
Requires the existing revised main trainer, validation loader and utilities.
Only fitting labels are permuted by default; validation and test labels remain
true. Optional strict null additionally independently permutes validation labels.
All permutations are fixed per fold/repeat, preserving class counts.
"""
import inspect, json, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import TensorDataset
from sklearn.metrics import confusion_matrix
import training_utils_validation as engine
from dataloader_5folds_validation import split_fold, make_loader
from train_eeg_evo_dual_graph_validation import factory, forward, loss_fn, optim_factory

def permute_dataset(dataset, seed):
    x,y=dataset.tensors
    if y.ndim!=1 or not torch.all((y==0)|(y==1)) or y.unique().numel()!=2:
        raise ValueError('Expected binary labels with both classes')
    order=torch.randperm(len(y),generator=torch.Generator().manual_seed(seed))
    shuffled=y[order]
    assert torch.equal(y.bincount(minlength=2),shuffled.bincount(minlength=2))
    audit=dict(original_labels=y.numpy(),shuffled_labels=shuffled.numpy(),permutation=order.numpy(),
               seed=np.asarray(seed),changed_fraction=np.asarray(float((y!=shuffled).float().mean())))
    return TensorDataset(x,shuffled),audit

def write_npz(path,**kwargs):
    engine.atomic(path,lambda f:np.savez_compressed(f,**kwargs))

def main():
    p=engine.parser(__doc__,'results/shuffled_labels_validation')
    p.add_argument('--model',choices=['EvoDG','EvoDG-Lite'],default='EvoDG-Lite')
    p.add_argument('--models',nargs='+',choices=['true_labels','shuffled_labels'],default=['shuffled_labels'])
    p.add_argument('--weight-decay',type=float,default=1e-4)
    p.add_argument('--validation-labels',choices=['true','shuffled'],default='true',
                   help='true: matched main checkpoint criterion; shuffled: strict null, independently permute validation labels')
    a=p.parse_args()
    if min(a.num_epochs,a.num_repeats,a.batch_size)<1:p.error('Positive epochs/repeats/batch size required')
    if not 0<a.val_fraction<1 or a.gap<0:p.error('Invalid validation split options')
    for k in ('folds','car_drone_ind','models'):
        v=getattr(a,k)
        if len(v)!=len(set(v)):p.error('Duplicate '+k)
    device=torch.device(a.device)
    if device.type=='cuda':
        if not torch.cuda.is_available() or (device.index or 0)>=torch.cuda.device_count():p.error('Invalid CUDA device')
        torch.cuda.set_device(device)
    from importlib.util import find_spec
    module='EEGEvoDualGraphGRU_Lite' if a.model=='EvoDG-Lite' else 'EEGEvoDualGraphGRU'
    spec=find_spec(module) if not a.audit_only else None
    if not a.audit_only and (spec is None or not spec.origin):p.error('Missing '+module+'.py')
    base=Path(a.output_dir)/a.interval
    sig=dict(args={k:v for k,v in vars(a).items() if k not in
        ('resume','audit_only','output_dir','folds','car_drone_ind','models')},
        data_sha256=engine.sha(a.mat_file),boundary_sha256=engine.sha(a.boundary_json) if a.boundary_json else None,
        source={Path(f).name:engine.sha(f) for f in [__file__,engine.__file__,inspect.getfile(split_fold),inspect.getfile(factory)]},
        model_sha256=engine.sha(spec.origin) if spec else None,torch_version=str(torch.__version__),
        selection='highest_validation_accuracy_first_tie',label_permutation='fixed_once_per_partition_and_run')
    for scenario in a.car_drone_ind:
        for fold in a.folds:
            datasets,info=split_fold(a.mat_file,fold,scenario,a.val_fraction,a.boundary_json,a.gap)
            print('Split',scenario,fold,info['class_counts'],flush=True)
            if a.audit_only:continue
            for mode in a.models:
                root=base/f'scenario_{scenario}'/mode
                for rep in range(1,a.num_repeats+1):
                    seed=a.base_seed+1000*(rep-1)+fold
                    dest=root/f'repeat_{rep}'/f'fold_{fold}'; dest.mkdir(parents=True,exist_ok=True)
                    done=dest/'completed.json'; cfg=dest/'config.json'; latest=dest/'latest.pth'
                    config=dict(signature=sig,scenario=scenario,fold=fold,repeat=rep,seed=seed,mode=mode,partition=info)
                    if cfg.exists():
                        if json.loads(cfg.read_text())!=config:raise ValueError(f'Configuration changed: {dest}; choose new directory')
                        if not a.resume:raise FileExistsError(f'{dest} exists; use --resume')
                    else:engine.write_json(cfg,config)
                    if done.exists():
                        required=['best.pth','latest.pth','predictions.npz','partition.json','epoch_history.csv']
                        if mode=='shuffled_labels':required.append('train_label_permutation.npz')
                        if mode=='shuffled_labels' and a.validation_labels=='shuffled':required.append('val_label_permutation.npz')
                        if not all((dest/f).exists() for f in required):raise RuntimeError(f'Incomplete artifacts: {dest}')
                        print('Skip',dest,flush=True); continue
                    engine.write_json(dest/'partition.json',info)
                    train,val=datasets['train'],datasets['val']
                    changed=None; val_changed=None
                    if mode=='shuffled_labels':
                        train,audit=permute_dataset(train,seed+1000000)
                        write_npz(dest/'train_label_permutation.npz',**audit,outer_train_indices=info['train_indices'])
                        changed=float(audit['changed_fraction'])
                        if a.validation_labels=='shuffled':
                            val,vaudit=permute_dataset(val,seed+2000000)
                            write_npz(dest/'val_label_permutation.npz',**vaudit,outer_train_indices=info['val_indices'])
                            val_changed=float(vaudit['changed_fraction'])
                    engine.seed_all(seed)
                    model=factory(a.model,a).to(device)
                    opt,sched=optim_factory(model,a)
                    history=[]; best=None; best_acc=-1.; best_epoch=0; first=1
                    if latest.exists():
                        state=torch.load(latest,map_location='cpu',weights_only=False)
                        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
                        sched.load_state_dict(state['scheduler'])
                        history=state['history']; best=state['best']; best_acc=state['best_acc']; best_epoch=state['best_epoch']
                        first=state['epoch']+1; engine.restore_rng(state['rng']); del state
                        engine.write_csv(dest/'epoch_history.csv',history)
                        print('Resume',dest,'epoch',first,flush=True)
                    for epoch in range(first,a.num_epochs+1):
                        t=time.perf_counter()
                        tr,*_=engine.epoch_pass(model,make_loader(train,a.batch_size,True,seed+epoch*100000),
                            device,lambda m,x:forward(a.model,m,x),loss_fn,opt,1.)
                        va,*_=engine.epoch_pass(model,make_loader(val,a.batch_size,False),
                            device,lambda m,x:forward(a.model,m,x),loss_fn)
                        lr=opt.param_groups[0]['lr']; sched.step()
                        if va['acc']>best_acc:best_acc=va['acc']; best_epoch=epoch; best=engine.cpu_state(model)
                        history.append(dict(epoch=epoch,lr=lr,best_epoch=best_epoch,best_val_acc=best_acc,
                            seconds=time.perf_counter()-t,**{'train_'+k:v for k,v in tr.items()},
                            **{'val_'+k:v for k,v in va.items()}))
                        engine.save(latest,dict(epoch=epoch,model=engine.cpu_state(model),optimizer=opt.state_dict(),
                            scheduler=sched.state_dict(),best=best,best_acc=best_acc,best_epoch=best_epoch,
                            history=history,rng=engine.rng_state()))
                        engine.save(dest/'best.pth',dict(model=best,epoch=best_epoch,val_acc=best_acc))
                        engine.write_csv(dest/'epoch_history.csv',history)
                        print(f'{mode} scenario={scenario} fold={fold} repeat={rep} epoch={epoch}/{a.num_epochs} train={tr["acc"]:.4f} val={va["acc"]:.4f} best={best_acc:.4f}',flush=True)
                    model.load_state_dict(best)
                    engine.save(dest/'best.pth',dict(model=best,epoch=best_epoch,val_acc=best_acc))
                    te,y,pred,probs=engine.epoch_pass(model,make_loader(datasets['test'],a.batch_size,False),
                        device,lambda m,x:forward(a.model,m,x),loss_fn)
                    cm=confusion_matrix(y,pred,labels=[0,1])
                    write_npz(dest/'predictions.npz',y_true=y,y_pred=pred,probabilities=probs,
                              confusion_matrix=cm,sample_index=info['test_indices'])
                    row=dict(model=a.model,mode=mode,scenario=scenario,interval=a.interval,fold=fold,repeat=rep,
                        seed=seed,best_epoch=best_epoch,best_val_acc=best_acc,n_train=len(train),n_val=len(val),
                        n_test=len(y),train_changed_fraction=changed,val_changed_fraction=val_changed,
                        validation_labels=a.validation_labels if mode=='shuffled_labels' else 'true',
                        **te,tn=int(cm[0,0]),fp=int(cm[0,1]),fn=int(cm[1,0]),tp=int(cm[1,1]))
                    engine.write_json(done,row); print('TEST',row,flush=True)
                    engine.summaries(root,a.num_repeats,len(a.folds))
                    del model,opt,sched,best
                    if device.type=='cuda':torch.cuda.empty_cache()
                engine.summaries(root,a.num_repeats,len(a.folds))

if __name__=='__main__':main()

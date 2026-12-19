#!/usr/bin/env python3
"""Benchmark the actual EmT-FACED model factory, without changing the models.
Run from EmT/classification. All measured costs are for precomputed rPSD
segments [B,16,32,7], not raw EEG acquisition or feature extraction.
PyTorch profiler FLOPs are PARTIAL (supported operators only); never treat
these as complete FLOPs for custom graph, recurrent, scan or eigensolver ops.
"""
import argparse
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import traceback

MODELS = {
    'EvoDG': 'EEGEvoDualGraphEmT', 'EmT': 'EmT', 'EMOD': 'EMOD_EmT',
    'DTFPNet': 'DTFPNet_EmT', 'EvoBrain': 'EvoBrain_EmT',
}


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    p.add_argument('--project-dir', default='.', help='EmT classification directory')
    p.add_argument('--output-dir', default='results/benchmark_emt_faced')
    p.add_argument('--device', default='cuda:0', help='cuda:0 or cpu')
    p.add_argument('--train-batch-size', type=int, default=16)
    p.add_argument('--inference-batch-size', type=int, default=16,
                   help='Additional batched inference, besides batch 1; 0 disables')
    p.add_argument('--infer-warmup', type=int, default=5)
    p.add_argument('--infer-iters', type=int, default=20)
    p.add_argument('--train-warmup', type=int, default=2)
    p.add_argument('--train-iters', type=int, default=5)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--dropout', type=float, default=.15)
    p.add_argument('--learning-rate', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=.01,
                   help='AdamW default in EmT train_model.py')
    p.add_argument('--label-smoothing', type=float, default=.1)
    p.add_argument('--evobrain-backend', choices=['native','reference'], default='native')
    p.add_argument('--input-file', help='Optional preprocessed, standardised rPSD .npy or .npz with x and optional y arrays')
    p.add_argument('--checkpoints-json', help='Optional JSON mapping benchmark names to state_dict files; all other models use fresh weights')
    p.add_argument('--epoch-samples', type=int, default=0, help='Optional training sample count for estimated epoch cost (excludes data loading/validation)')
    p.add_argument('--no-flops', action='store_true')
    p.add_argument('--no-train', action='store_true')
    p.add_argument('--timeout', type=float, default=1800, help='Maximum seconds per model worker; 0 disables')
    p.add_argument('--worker', choices=MODELS, help=argparse.SUPPRESS)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if min(a.train_batch_size, a.infer_iters, a.train_iters, a.threads) < 1 or a.train_batch_size < 2:
        p.error('Training batch size must be >=2; iteration and thread counts must be positive.')
    if min(a.infer_warmup,a.train_warmup,a.inference_batch_size,a.epoch_samples,a.timeout)<0:
        p.error('Warmups, additional batch size, epoch samples and timeout must be nonnegative.')
    return a


def dump(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def csv_write(path, rows):
    if not rows: return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()


def factory_args(a, name):
    # Identical fields to main-FACED_updated.py / base.utils.get_model.
    return argparse.Namespace(model=MODELS[name], num_channel=32, num_feature=7,
        num_class=2, layers_graph=[1,2], layers_transformer=4, num_adj=2,
        hidden_graph=32, K=3, num_head=16, dim_head=32, dropout=a.dropout,
        graph2token='Linear', encoder_type='Cheby', alpha=.4,
        evobrain_backend=a.evobrain_backend, num_time=5000,
        sampling_rate=250, segment=20, sub_segment=4, sub_overlap=.75,
        data_format='rPSD')


def worker(a):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch import nn
    name = a.worker
    dest = Path(a.output_dir)/name; dest.mkdir(parents=True, exist_ok=True)
    result = {'model':name,'factory_name':MODELS[name], 'status':'started',
              'input_shape':'16x32x7','dtype':'float32','device':a.device,
              'train_batch_size':a.train_batch_size,'inference_batch_size':a.inference_batch_size,
              'flops_definition':'partial PyTorch operator FLOPs; not total model FLOPs'}
    details = {'factory_args':vars(factory_args(a,name)), 'settings':vars(a), 'phases':{}}
    def save():
        dump(dest/'result.json',result); dump(dest/'details.json',details)
    save()
    try:
        torch.set_num_threads(a.threads)
        torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
        dev=torch.device(a.device)
        gpu=dev.type=='cuda'
        if gpu:
            if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; use --device cpu only for CPU benchmarking.')
            torch.cuda.set_device(dev)
            torch.cuda.manual_seed_all(a.seed)
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        if hasattr(torch,'set_float32_matmul_precision'): torch.set_float32_matmul_precision('highest')
        details['environment']={'torch':torch.__version__, 'cuda':torch.version.cuda,
            'python':sys.version,'platform':platform.platform(),'cpu':platform.processor(),
            'threads':torch.get_num_threads(), 'gpu':torch.cuda.get_device_name(dev) if gpu else None,
            'gpu_total_mib':torch.cuda.get_device_properties(dev).total_memory/2**20 if gpu else None,
            'tf32':False,'cudnn_deterministic':True}
        result['hardware']=details['environment']['gpu'] or platform.machine()
        # Import local training factory, not a substitute model definition.
        sys.path.insert(0,str(Path(a.project_dir).resolve()))
        from base.utils import get_model
        cfg=factory_args(a,name)
        model=get_model(cfg).to(device=dev,dtype=torch.float32)
        details['factory_source']=inspect.getfile(get_model)
        details['factory_sha256']=sha(details['factory_source'])
        details['model_source']=inspect.getfile(type(model))
        details['model_sha256']=sha(details['model_source'])
        details['model_class']=type(model).__name__
        details['model_repr']=str(model)
        if name=='EvoBrain':
            details['evobrain_runtime']={k:getattr(model,k,None) for k in ('edge_chunk_size','node_chunk_size','activation_checkpoint','top_k','agg')}
            result['evobrain_backend']=a.evobrain_backend
        ckpt=None
        if a.checkpoints_json:
            ckpt=json.loads(Path(a.checkpoints_json).read_text()).get(name)
        if ckpt:
            weights=torch.load(ckpt,map_location='cpu',weights_only=True)
            model.load_state_dict(weights,strict=True); del weights
            details['checkpoint_sha256']=sha(ckpt)
        result['weights']='checkpoint' if ckpt else 'random_initialisation'
        details['checkpoint']=ckpt
        result['parameters']=sum(p.numel() for p in model.parameters())
        result['trainable_parameters']=sum(p.numel() for p in model.parameters() if p.requires_grad)
        result['parameters_M']=result['parameters']/1e6
        result['parameter_size_MiB']=sum(p.numel()*p.element_size() for p in model.parameters())/2**20
        result['parameter_and_buffer_size_MiB']=(sum(p.numel()*p.element_size() for p in model.parameters())+sum(b.numel()*b.element_size() for b in model.buffers()))/2**20
        save()
        # Same seeded input bank across all model workers. Keep inputs resident
        # on the selected device; latency excludes host-to-device transfers.
        bank_size=max(a.train_batch_size,a.inference_batch_size,1)*max(a.infer_iters+a.infer_warmup,a.train_iters+a.train_warmup,1)
        rng=np.random.default_rng(a.seed)
        if a.input_file:
            obj=np.load(a.input_file,allow_pickle=False)
            if isinstance(obj,np.lib.npyio.NpzFile):
                if 'x' not in obj: raise ValueError('NPZ requires x array')
                xs=obj['x']; ys=obj['y'] if 'y' in obj else None; obj.close()
            else: xs=obj; ys=None
            if xs.ndim!=4 or tuple(xs.shape[1:])!=(16,32,7) or len(xs)==0:
                raise ValueError('Input must be [N,16,32,7] with N>0')
            if ys is not None and (ys.shape!=(len(xs),) or not np.isin(ys,[0,1]).all()):
                raise ValueError('Optional y must be [N] with binary labels 0/1')
            ids=rng.choice(len(xs),size=bank_size,replace=bank_size>len(xs))
            bank=np.asarray(xs[ids],dtype=np.float32)
            labels=np.asarray(ys[ids],dtype=np.int64) if ys is not None else rng.integers(0,2,size=bank_size,dtype=np.int64)
            result['input_source']='real_preprocessed_rPSD'
            details['input_file']=str(a.input_file); details['input_sha256']=sha(a.input_file)
            details['labels']='provided' if ys is not None else 'synthetic'
        else:
            bank=rng.standard_normal((bank_size,16,32,7),dtype=np.float32)
            labels=rng.integers(0,2,size=bank_size,dtype=np.int64)
            result['input_source']='synthetic_standard_normal'
            details['labels']='synthetic'
        if not np.isfinite(bank).all(): raise ValueError('Non-finite input values')
        def sync():
            if gpu: torch.cuda.synchronize(dev)
        def clear():
            import gc
            gc.collect()
            if gpu: torch.cuda.empty_cache(); sync()
        def batch(i,b):
            start=(i*b)%(len(bank)-b+1)
            return torch.from_numpy(bank[start:start+b]).to(dev),torch.from_numpy(labels[start:start+b]).to(dev)
        def logits(x):
            y=model(x)
            if not isinstance(y,torch.Tensor) or tuple(y.shape)!=(x.shape[0],2):
                raise RuntimeError(f'Expected [B,2] logits; received {type(y)} {getattr(y,"shape",None)}')
            return y
        def measure(phase,b,warm,n,fn):
            clear()
            samples=[]; peaks=[]; reserved=[]; incremental=[]
            for i in range(warm+n):
                x,y=batch(i,b); sync()
                if gpu:
                    base=torch.cuda.memory_allocated(dev); torch.cuda.reset_peak_memory_stats(dev)
                t=time.perf_counter(); out=fn(x,y); sync(); elapsed=(time.perf_counter()-t)*1000
                if i>=warm:
                    samples.append(elapsed)
                    if gpu:
                        peak=torch.cuda.max_memory_allocated(dev)
                        peaks.append(peak/2**20); reserved.append(torch.cuda.max_memory_reserved(dev)/2**20)
                        incremental.append((peak-base)/2**20)
                del out,x,y
            row={'batch_size':b,'iterations':n,'warmup':warm,'mean_ms':float(np.mean(samples)),
                 'sd_ms':float(np.std(samples,ddof=1)) if n>1 else 0.,'p50_ms':float(np.median(samples)),
                 'p95_ms':float(np.percentile(samples,95)), 'mean_ms_per_sample':float(np.mean(samples)/b),
                 'samples_per_second':float(1000*b/np.mean(samples)),
                 'peak_allocated_MiB':max(peaks) if gpu else None,
                 'peak_reserved_MiB':max(reserved) if gpu else None,
                 'peak_incremental_allocated_MiB':max(incremental) if gpu else None}
            details['phases'][phase]=row
            result.update({f'{phase}_{k}':v for k,v in row.items()})
            csv_write(dest/f'{phase}_timings.csv',[{'iteration':i+1,'batch_size':b,'elapsed_ms':v} for i,v in enumerate(samples)])
            print(f'{name} {phase}: {row["mean_ms"]:.3f} ms/batch, peak allocated {row["peak_allocated_MiB"]} MiB',flush=True)
            save()
        def phase(name_, fn):
            try: fn(); result[name_+'_status']='ok'
            except Exception as e:
                result[name_+'_status']='failed'; details['phases'][name_]={'error':str(e),'traceback':traceback.format_exc()}
                print(f'{name} {name_}: {e}',flush=True)
            clear(); save()
        model.eval()
        @torch.inference_mode()
        def inference(x,y): return logits(x)
        phase('infer_b1',lambda:measure('infer_b1',1,a.infer_warmup,a.infer_iters,inference))
        if a.inference_batch_size>1:
            phase('infer_batch',lambda:measure('infer_batch',a.inference_batch_size,a.infer_warmup,a.infer_iters,inference))
        if not a.no_flops:
            def profile():
                # CPU activity records the dispatched ATen operators even for
                # CUDA tensors. This is intentionally only a partial count.
                x,y=batch(0,1); sync()
                with torch.inference_mode(),torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as prof:
                    out=logits(x); sync()
                ops=[{'operator':e.key,'calls':e.count,'reported_flops':int(e.flops or 0)} for e in prof.key_averages()]
                csv_write(dest/'profiler_operators.csv',ops)
                total=sum(r['reported_flops'] for r in ops)
                result['partial_inference_FLOPs']=total if total>0 else None
                result['partial_inference_MFLOPs']=total/1e6 if total>0 else None
                details['profiler']={'batch_size':1,'coverage':'only operators with PyTorch FLOP formulas; custom ops, scans, eig, GRU and other operations may be omitted; no total estimate', 'counted_operator_types':sum(r['reported_flops']>0 for r in ops),'uncounted_operator_types':sum(r['reported_flops']==0 for r in ops)}
                del out,x,y,prof
            phase('flops',profile)
        if not a.no_train:
            model.train()
            optimizer=torch.optim.AdamW(model.parameters(),lr=a.learning_rate,weight_decay=a.weight_decay)
            loss_fn=nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
            def train(x,y):
                optimizer.zero_grad(set_to_none=True)
                loss=loss_fn(logits(x),y); loss.backward(); optimizer.step()
                return loss.detach()
            phase('train',lambda:measure('train',a.train_batch_size,a.train_warmup,a.train_iters,train))
            optimizer.zero_grad(set_to_none=True)
            if a.epoch_samples and result.get('train_status')=='ok':
                import math
                result['estimated_epoch_seconds']=math.ceil(a.epoch_samples/a.train_batch_size)*result['train_mean_ms']/1000
                details['epoch_estimate']='full-size training steps only; excludes loading, validation, testing and checkpoint I/O'
        required=['infer_b1']+(['infer_batch'] if a.inference_batch_size>1 else [])+(['flops'] if not a.no_flops else [])+(['train'] if not a.no_train else [])
        result['status']='ok' if all(result.get(k+'_status')=='ok' for k in required) else 'partial'
    except Exception as e:
        result['status']='failed'; result['error']=str(e); details['traceback']=traceback.format_exc()
        print(f'{name}: {e}',flush=True)
    finally: save()


def parent(a):
    root=Path(a.output_dir).resolve(); root.mkdir(parents=True,exist_ok=True)
    dump(root/'benchmark_config.json',vars(a))
    rows=[]
    # Run isolated processes so each model starts with a fresh CUDA allocator;
    # failed imports or OOMs do not prevent the other baselines from running.
    for name in a.models:
        target=root/name/'result.json'; target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists(): target.unlink()
        cmd=[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],'--worker',name]
        print(f'\n===== {name} =====',flush=True)
        try:
            r=subprocess.run(cmd,timeout=a.timeout or None,check=False)
            row=json.loads(target.read_text()) if target.exists() else {'model':name,'status':'failed','error':f'Worker exit {r.returncode}'}
            if r.returncode: row.update(status='failed',error=f'Worker exit {r.returncode}')
        except subprocess.TimeoutExpired:
            row=json.loads(target.read_text()) if target.exists() else {'model':name}
            row.update(status='timeout',error=f'Model exceeded {a.timeout} seconds')
            dump(target,row)
        rows.append(row); csv_write(root/'benchmark_full.csv',rows)
        fields=['model','status','parameters_M','parameter_size_MiB','partial_inference_MFLOPs',
                'infer_b1_mean_ms','infer_b1_p50_ms','infer_b1_p95_ms','infer_b1_peak_allocated_MiB',
                'inference_batch_size','infer_batch_mean_ms_per_sample','infer_batch_samples_per_second',
                'train_batch_size','train_mean_ms','train_mean_ms_per_sample','train_samples_per_second',
                'train_peak_allocated_MiB','estimated_epoch_seconds','input_source','hardware','error']
        csv_write(root/'benchmark_summary.csv',[{k:r.get(k) for k in fields} for r in rows])
    print('\nFINAL RESULTS (partial MFLOPs are NOT total FLOPs)',flush=True)
    print(f'{"Model":12} {"Params M":>10} {"partial MFLOPs":>16} {"B1 ms":>10} {"Train ms/step":>15} {"Status":>10}')
    def fmt(v): return f'{v:.3f}' if isinstance(v,(int,float)) else 'N/A'
    for r in rows:
        print(f'{r["model"]:12} {fmt(r.get("parameters_M")):>10} {fmt(r.get("partial_inference_MFLOPs")):>16} {fmt(r.get("infer_b1_mean_ms")):>10} {fmt(r.get("train_mean_ms")):>15} {r["status"]:>10}')
    print(f'CSV results: {root / "benchmark_summary.csv"}')


if __name__=='__main__':
    a=arguments()
    if a.dry_run:
        for name in a.models: print(name,vars(factory_args(a,name)))
    elif a.worker: worker(a)
    else: parent(a)

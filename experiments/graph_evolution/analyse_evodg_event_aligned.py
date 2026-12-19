#!/usr/bin/env python3
"""Post-process train_evodg_m9_validation.py outputs; no training or GPU required.

Example:
 python analyse_evodg_m9_event_aligned.py --mat-file Data/spilit_full_loop.mat \
    --results-dir results/evodg_m9_full_both

Default: use run_config.json to verify the dataset hash, configuration and expected
runs. Refuse incomplete experiments unless --allow-partial is explicitly given.
Figures and CSVs are saved in a separate analysis folder; source runs are untouched.
Dependencies: numpy scipy pandas matplotlib.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCENARIOS = {1: "Ground", 2: "Aerial"}
NAMES = {"full": "Chronological", "shuffled_windows": "Shuffled training",
         "inference_shuffling": "Inference shuffling", "fixed_gate": "Fixed gate",
         "no_smoothness": "No smoothness"}
COLORS = dict(zip(NAMES, ["#2166ac", "#d95f02", "#39865a", "#8c6bb1", "#777777"]))
KEYS = ["scenario", "config", "repeat", "fold"]
METRICS = ["accuracy", "macro_f1", "balanced_accuracy", "alpha_mean", "alpha_sd",
           "alpha_within_sample_sd", "graph_variation",
           "graph_processing_order_variation", "row_error_mean", "row_error_max"]
POINTS = METRICS[:3]


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mat-file", required=True, type=Path)
    p.add_argument("--results-dir", required=True, type=Path, help="Training output directory or its MAT-stem subdirectory")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--post-start", type=float, default=None,
                   help="Post-cue horizon start in seconds. Inferred from manifest 0-4s, 4-8s or 8-12s otherwise.")
    p.add_argument("--dpi", type=int, default=300)
    return p.parse_args()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def vector(x, name):
    a = np.asarray(x).reshape(-1)
    require(np.issubdtype(a.dtype, np.number) and np.isfinite(a).all() and
            np.equal(a, np.rint(a)).all(), f"{name}: expected integer-valued vector")
    return a.astype(np.int64)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read_indices(mat, scenario, fold, split):
    """Same zero-based cell offsets and row order as validation dataloader."""
    offset = 6 * (scenario - 1) + (3 if split == "test" else 0)
    cells = mat[fold - 1, 0][0, :]
    seq = cells[offset]
    ix = vector(cells[offset + 1], "MAT segment indices")
    labels = vector(cells[offset + 2], "MAT labels")
    require(seq.dtype == object and seq.size == len(ix) == len(labels),
            f"MAT shape mismatch: scenario={scenario}, fold={fold}, split={split}")
    require(np.isin(ix, np.arange(1, 11)).all(), "Segment indices must be 1..10")
    require(np.array_equal(labels, (ix >= 6).astype(int)), "Pre/post label mismatch with segment index 1..10")
    # Only infer anonymous sequence blocks when the ENTIRE outer array matches
    # consecutive 1..10 exactly. This is never interpreted as participant identity.
    blocks = len(ix) % 10 == 0 and np.array_equal(ix, np.tile(np.arange(1, 11), len(ix)//10))
    return ix, labels, blocks


def load_gate(path, ix, labels, blocks, expected_ids, w, shuffled):
    with np.load(path, allow_pickle=False) as d:
        ids = vector(d["sample_index"], "saved sample_index")
        y = vector(d["labels"], "saved labels")
        alpha = np.asarray(d["alpha_chronological"], dtype=float)
        proc = np.asarray(d["alpha_processing"], dtype=float)
        perm = np.asarray(d["permutation"])
    require(len(ids) and len(ids) == len(y) and alpha.shape == proc.shape == perm.shape == (len(ids), w),
            f"{path}: inconsistent gate dimensions")
    require(np.array_equal(np.sort(ids), np.sort(expected_ids)) and len(np.unique(ids)) == len(ids),
            f"{path}: indices do not cover the expected partition exactly once")
    require(np.all((ids >= 0) & (ids < len(ix))) and np.array_equal(labels[ids], y),
            f"{path}: saved predictions/labels do not align with original MAT indices")
    require(np.issubdtype(perm.dtype, np.integer) and
            np.array_equal(np.sort(perm, axis=1), np.broadcast_to(np.arange(w), perm.shape)),
            f"{path}: invalid permutation")
    require(np.isnan(proc[:, 0]).all() and np.isfinite(proc[:, 1:]).all() and
            np.all((proc[:, 1:] >= 0) & (proc[:, 1:] <= 1)), f"{path}: invalid processing gates")
    require(np.allclose(alpha, np.take_along_axis(proc, np.argsort(perm, axis=1), axis=1),
                        equal_nan=True), f"{path}: chronological gate mismatch")
    require(shuffled or np.array_equal(perm, np.broadcast_to(np.arange(w), perm.shape)),
            f"{path}: chronological configuration unexpectedly shuffled")
    # An undefined initial step is NOT a zero gate, and is never imputed.
    return ids, y, alpha, ix[ids], ids // 10 if blocks else np.full(len(ids), -1)


def long_gates(path, info, mat_info, expected_ids, w, shuffled, post_start):
    ids, y, a, segment, block = load_gate(path, *mat_info, expected_ids, w, shuffled)
    start = np.where(segment <= 5, -4 + (segment - 1)*.5, post_start + (segment-6)*.5)
    centres = np.round(start[:, None] + (np.arange(w)+.5)*2/w, 8)
    n = len(ids)
    df = pd.DataFrame(dict(sample_index=np.repeat(ids, w), segment=np.repeat(segment, w),
                           label=np.repeat(y, w), sequence_block=np.repeat(block, w),
                           window=np.tile(np.arange(1,w+1), n),
                           time_s=centres.ravel(), alpha=a.ravel()))
    for k,v in info.items():
        df[k] = v
    return df.dropna(subset=["alpha"])


def summarise_values(frame, group, metric="alpha"):
    return frame.groupby(group, sort=True, dropna=False)[metric].agg(
        mean="mean", sd=lambda x: x.std(ddof=0), n_runs="size").reset_index()


def aggregate_gate(g):
    # Each series is first reduced within each run. For event time, average
    # overlapping observations within anonymous sequence block when verified.
    # Otherwise take a mean by segment position first, then average segment
    # positions equally at each time (no invented sequence/subject identifiers).
    segments = g.groupby(KEYS+["segment","label","sample_index"], as_index=False).alpha.mean()
    seg_run = segments.groupby(KEYS+["segment","label"], as_index=False).alpha.mean()
    win_run = g.groupby(KEYS+["window","label"], as_index=False).alpha.mean()
    event_parts = []
    for key, r in g.groupby(KEYS):
        if (r.sequence_block >= 0).all():
            r1 = r.groupby(["sequence_block","label","time_s"], as_index=False).alpha.mean()
        else:
            r1 = r.groupby(["segment","label","time_s"], as_index=False).alpha.mean()
        r2 = r1.groupby(["label","time_s"], as_index=False).alpha.mean()
        for k,v in zip(KEYS,key):
            r2[k] = v
        event_parts.append(r2)
    time_run = pd.concat(event_parts, ignore_index=True)
    return seg_run, win_run, time_run


def metrics_summary(runs):
    rows = []
    for (s,c), r in runs.groupby(["scenario","config"]):
        d = dict(scenario=s,config=c,completed_runs=len(r),completed_folds=r.fold.nunique())
        for m in METRICS:
            scale = 100 if m in POINTS else 1
            d[m+"_mean"] = r[m].mean()*scale
            d[m+"_sd"] = r[m].std(ddof=0)*scale
            d[m+"_fold_mean_sd"] = r.groupby("fold")[m].mean().std(ddof=1)*scale
        d["row_error_worst"] = r.row_error_max.max()
        rows.append(d)
    return pd.DataFrame(rows)


def paired(runs):
    base = runs[runs.config=="full"]
    out = []
    for c in sorted(set(runs.config)-{"full"}):
        z = runs[runs.config==c].merge(base,on=["scenario","repeat","fold"],suffixes=("_alt","_full"),validate="one_to_one")
        require((z.seed_alt==z.seed_full).all(), f"{c}: unmatched seeds")
        for _,r in z.iterrows():
            d = dict(scenario=r.scenario,config=c,repeat=r.repeat,fold=r.fold)
            for m in METRICS:
                d["delta_"+m+("_pp" if m in POINTS else "")] = (r[m+"_alt"]-r[m+"_full"])*(100 if m in POINTS else 1)
            out.append(d)
    return pd.DataFrame(out)


def savefig(fig,out,name,dpi):
    fig.tight_layout()
    fig.savefig(out/(name+".png"),dpi=dpi,bbox_inches="tight")
    fig.savefig(out/(name+".pdf"),bbox_inches="tight")
    plt.close(fig)


def curves(data, x, name, out, dpi, ylabel, xlabel, by_label=False, cue=False):
    scenarios = sorted(data.scenario.unique())
    fig,axs = plt.subplots(1,len(scenarios),figsize=(6.4*len(scenarios),4.3),squeeze=False,sharey=True)
    for ax,s in zip(axs[0],scenarios):
        r=data[data.scenario==s]
        for c in r.config.unique():
            q=r[r.config==c]
            for label,t in q.groupby("label") if by_label else [(None,q)]:
                t=t.sort_values(x)
                # Separate pre/post curves, never interpolate over cue or missing data.
                xx=t[x].to_numpy(float); yy=t["mean"].to_numpy(float); sd=t.sd.to_numpy(float)
                lab=NAMES.get(c,c) + ((" / pre-cue" if label==0 else " / post-cue") if by_label and not cue else "")
                ax.plot(xx,yy,label=lab, color=COLORS.get(c,"#777777"),
                        linestyle="--" if by_label and not cue and label==1 else "-",marker="o" if x=="segment" else None,ms=3)
                ax.fill_between(xx,np.clip(yy-sd,0,1),np.clip(yy+sd,0,1),color=COLORS.get(c,"#777777"),alpha=.12)
        if cue: ax.axvline(0 if x=="time_s" else 5.5,ls=":",color="black",lw=1)
        if x=="segment": ax.set_xticks(range(1,11))
        ax.set(title=SCENARIOS[s],xlabel=xlabel,ylabel=ylabel,ylim=(0,1))
        ax.grid(alpha=.2)
        handles,labels=ax.get_legend_handles_labels(); uniq=dict(zip(labels,handles))
        ax.legend(uniq.values(),uniq.keys(),fontsize=8,frameon=False)
    savefig(fig,out,name,dpi)


def variation_plot(summary,out,dpi):
    scenarios=sorted(summary.scenario.unique())
    fig,axs=plt.subplots(1,len(scenarios),figsize=(6.2*len(scenarios),4.4),squeeze=False,sharey=True)
    for ax,s in zip(axs[0],scenarios):
        r=summary[summary.scenario==s]
        x=np.arange(len(r)); width=.36
        for j,m in enumerate(["graph_variation","graph_processing_order_variation"]):
            ax.bar(x+(j-.5)*width,r[m+"_mean"]*1e4,width,yerr=r[m+"_sd"]*1e4,capsize=3,
                   color=["#2166ac","#e49a56"][j],label=["Chronological order","Processing order"][j])
        ax.set_xticks(x,[NAMES.get(c,c) for c in r.config],rotation=16,ha="right")
        ax.set(title=SCENARIOS[s],ylabel="Mean squared graph variation (×10⁻⁴)")
        ax.legend(frameon=False,fontsize=8); ax.grid(axis="y",alpha=.2)
    savefig(fig,out,"S17_graph_variation",dpi)


def main():
    a=arguments()
    root=a.results_dir
    if not (root/"run_config.json").is_file():
        root=root/a.mat_file.stem
    manifest=json.loads((root/"run_config.json").read_text())
    require(manifest.get("mat_sha256")==sha256(a.mat_file),"MAT SHA-256 differs from training manifest (or missing): cannot safely align.")
    require(manifest["seq_len"]/manifest["sfreq"]==2,"This script requires 2-second segments")
    w=int(manifest["num_windows"])
    horizon=manifest["interval"].lower().replace(" ","")
    starts={"0-4s":0.,"4-8s":4.,"8-12s":8.}
    post_start=a.post_start if a.post_start is not None else starts.get(horizon)
    require(post_start is not None,"Specify --post-start when manifest interval is unspecified")
    require(np.isfinite(post_start) and post_start>=0,"Invalid post-cue start")
    require(horizon not in starts or post_start==starts[horizon],"--post-start contradicts manifest interval")
    mat=loadmat(a.mat_file,variable_names=["Data_cell"])["Data_cell"]
    expected=[(s,c,r,f) for s in manifest["car_drone_ind"] for c in manifest["configs"]
              for r in range(1,manifest["num_repeats"]+1) for f in manifest["folds"]]
    gates=[]; hist=[]; runs=[]; audits=[]; missing=[]; index_cache={}
    for s,c,r,f in expected:
        path=root/f"scenario_{s}"/c/f"repeat_{r}_fold_{f}"
        if not (path/"completed.json").is_file():
            missing.append(str(path)); continue
        row=json.loads((path/"completed.json").read_text())
        require((row["scenario"],row["config"],row["repeat"],row["fold"])==(s,c,r,f)
                and row["model"]==manifest["model"] and row["interval"]==manifest["interval"]
                and row["num_windows"]==w,"Run manifest mismatch: "+str(path))
        if (s,f) not in index_cache:
            index_cache[s,f]=read_indices(mat,s,f,"test")
        mi=index_cache[s,f]
        require(row["n_test"]==len(mi[0]),"Testing sample count differs from MAT")
        info=dict(zip(KEYS,(s,c,r,f)))
        test_ids=np.arange(len(mi[0]))
        modes=[(c,"test_best.npz","")]
        if c=="full" and manifest.get("test_order_perturbation",True):
            modes.append(("inference_shuffling","test_shuffled_inference.npz","shuffled_inference_"))
        for mode,filename,prefix in modes:
            orig=dict(info,config=mode)
            g=long_gates(path/"gates"/filename,orig,mi,test_ids,w,
                         mode in ("shuffled_windows","inference_shuffling"),post_start)
            # Cross-check recorded alpha against actual saved finite values.
            require(np.isclose(g.alpha.mean(),row[prefix+"alpha_mean"],atol=1e-6),"Gate mean mismatch")
            with np.load(path/"gates"/filename,allow_pickle=False) as z:
                y=vector(z["labels"],"labels"); pred=vector(z["predictions"],"predictions")
            require(pred.shape==y.shape and np.isin(pred,[0,1]).all(),"Invalid predictions")
            require(np.isclose(np.mean(pred==y),row[prefix+"accuracy"],atol=1e-7),"Accuracy mismatch")
            require(set(y)=={0,1},"Both classes required in test fold")
            recall=[]; f1=[]
            for lab in (0,1):
                tp=int(np.sum((y==lab)&(pred==lab)))
                actual=int(np.sum(y==lab)); predicted=int(np.sum(pred==lab))
                recall.append(tp/actual); f1.append(2*tp/(actual+predicted))
            require(np.isclose(np.mean(recall),row[prefix+"balanced_accuracy"],atol=1e-7)
                    and np.isclose(np.mean(f1),row[prefix+"macro_f1"],atol=1e-7),
                    "BACC or Macro-F1 differs from saved predictions")

            gates.append(g)
            runs.append(dict(orig,seed=row["seed"],best_epoch=row["best_epoch"],model=row["model"],
                             **{m:float(row[prefix+m]) for m in METRICS}))
            audits.append(dict(orig,n_test=len(mi[0]),n_gates=len(g),sequence_blocks_verified=mi[2],
                               n_pre=int(sum(mi[1]==0)),n_post=int(sum(mi[1]==1))))
        h=pd.read_csv(path/"epoch_history.csv")
        require(np.array_equal(h.epoch.to_numpy(),np.arange(1,manifest["num_epochs"]+1)),
                f"{path}: incomplete epoch history")
        for k,v in info.items(): h[k]=v
        hist.append(h[KEYS+["epoch","alpha_mean","val_alpha_mean"]].rename(columns={"alpha_mean":"alpha"}))
    if missing and not a.allow_partial:
        raise ValueError(f"{len(missing)} incomplete runs. Finish training or explicitly use --allow-partial. First: {missing[0]}")
    require(bool(gates),"No completed runs found")
    out=a.output_dir or root/"event_aligned_analysis"
    out.mkdir(parents=True,exist_ok=True)
    gate=pd.concat(gates,ignore_index=True); runs=pd.DataFrame(runs); audit=pd.DataFrame(audits)
    seg,win,time=aggregate_gate(gate)
    summary=metrics_summary(runs)
    pairs=paired(runs)
    hs=pd.concat(hist,ignore_index=True)
    series={}
    for name,frame,x in [("segment",seg,"segment"),("internal_window",win,"window"),("event_time",time,"time_s")]:
        frame.to_csv(out/f"{name}_per_run.csv",index=False)
        series[name]=summarise_values(frame,["scenario","config",x,"label"])
        series[name].to_csv(out/f"{name}_summary.csv",index=False)
        frame.groupby(["scenario","config","fold",x,"label"],as_index=False).alpha.mean().to_csv(out/f"{name}_fold_means.csv",index=False)
    training=summarise_values(hs,["scenario","config","epoch"])
    validation=summarise_values(hs.rename(columns={"val_alpha_mean":"validation_alpha"}),["scenario","config","epoch"],"validation_alpha")
    training.to_csv(out/"training_gate_summary.csv",index=False)
    validation.to_csv(out/"validation_gate_summary.csv",index=False)
    audit.to_csv(out/"alignment_audit.csv",index=False)
    coverage=gate.groupby(KEYS+["segment","label"],as_index=False).agg(n_samples=("sample_index","nunique"),n_gates=("alpha","size"))
    coverage.to_csv(out/"segment_coverage.csv",index=False)
    scenario_comparison=[]
    if {1,2}.issubset(set(summary.scenario)):
        for c in sorted(set(summary[summary.scenario==1].config)&set(summary[summary.scenario==2].config)):
            gr=summary[(summary.scenario==1)&(summary.config==c)].iloc[0]
            ar=summary[(summary.scenario==2)&(summary.config==c)].iloc[0]
            d=dict(config=c,n_ground=int(gr.completed_runs),n_aerial=int(ar.completed_runs))
            for m in METRICS:
                d[m+"_ground"]=gr[m+"_mean"]; d[m+"_aerial"]=ar[m+"_mean"]
                d[m+"_aerial_minus_ground"]=ar[m+"_mean"]-gr[m+"_mean"]
            scenario_comparison.append(d)
        pd.DataFrame(scenario_comparison).to_csv(out/"scenario_descriptive_comparison.csv",index=False)

    runs.to_csv(out/"run_metrics.csv",index=False); summary.to_csv(out/"metrics_summary.csv",index=False)
    pairs.to_csv(out/"paired_differences.csv",index=False)
    if not pairs.empty:
        pairs.groupby(["scenario","config","fold"],as_index=False)[[k for k in pairs if k.startswith("delta_")]].mean().to_csv(out/"paired_fold_mean_differences.csv",index=False)
    gate.to_csv(out/"event_aligned_gate_values.csv",index=False)
    # Within-run pre/post contrast uses equal segment-position means.
    class_run=seg.groupby(KEYS+["label"],as_index=False).alpha.mean()
    contrast=class_run.pivot(index=KEYS,columns="label",values="alpha").reset_index()
    contrast_summary=None
    if 0 in contrast and 1 in contrast:
        contrast=contrast.rename(columns={0:"pre_mean",1:"post_mean"})
        contrast["post_minus_pre"]=contrast.post_mean-contrast.pre_mean
        contrast.to_csv(out/"pre_post_gate_per_run.csv",index=False)
        contrast_summary=summarise_values(contrast,["scenario","config"],"post_minus_pre")
        contrast_summary.to_csv(out/"pre_post_gate_summary.csv",index=False)
    figdir=out/"figures"; figdir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":11,"axes.labelweight":"bold","axes.spines.top":False,"axes.spines.right":False})
    curves(training,"epoch","S13_training_gate",figdir,a.dpi,"Mean training gate","Epoch")
    curves(series["internal_window"],"window","S14_internal_window_gate",figdir,a.dpi,"Mean gate (± run SD)","Internal window",True)
    curves(series["segment"],"segment","S15_segment_gate",figdir,a.dpi,"Mean gate (± run SD)","Segment index",True,True)
    curves(series["event_time"],"time_s","S16_event_aligned_gate",figdir,a.dpi,"Mean gate (± run SD)","Seconds relative to cue",True,True)
    variation_plot(summary,figdir,a.dpi)
    notes=["M9 event-aligned descriptive report",f"Model: {manifest['model']}; horizon: {manifest['interval']}; {len(expected)-len(missing)}/{len(expected)} completed training runs",
           "All reported SDs are descriptive across runs (ddof=0); repeated runs and overlapping segments are not independent.",
           "Gate alpha weights the previous shared graph. First processed step is undefined and excluded.",
           "Event time = segment start + nominal internal window centre; graph states reset per segment.",
           "Overlaps averaged within verified consecutive 1..10 sequence blocks; otherwise equally weighted segment-position means per time within run.",
           "No participant IDs or physiological onset detection inferred. No significance/equivalence claim."]
    for _,q in summary.iterrows():
        notes.append(f"{SCENARIOS[q.scenario]} / {q.config}: n={q.completed_runs}; Acc={q.accuracy_mean:.2f} ± {q.accuracy_sd:.2f}%; F1={q.macro_f1_mean:.2f} ± {q.macro_f1_sd:.2f}%; BACC={q.balanced_accuracy_mean:.2f} ± {q.balanced_accuracy_sd:.2f}%; alpha={q.alpha_mean_mean:.4f}; within-sample SD={q.alpha_within_sample_sd_mean:.4f}; chronological variation={q.graph_variation_mean:.3e}; processing variation={q.graph_processing_order_variation_mean:.3e}; max row error={q.row_error_worst:.3e}.")
    for (s,c),r in pairs.groupby(["scenario","config"]) if not pairs.empty else []:
        b=runs[(runs.scenario==s)&(runs.config=="full")].set_index(["repeat","fold"])
        alt=runs[(runs.scenario==s)&(runs.config==c)].set_index(["repeat","fold"])
        z=alt.join(b,lsuffix="_a",rsuffix="_b",how="inner")
        denom=z.graph_variation_b.mean()
        ratio=z.graph_variation_a.mean()/denom if denom>0 else float("nan")
        notes.append(f"{SCENARIOS[s]} / {c} vs full (matched n={len(r)}): accuracy change {r.delta_accuracy_pp.mean():+.2f} pp; Macro-F1 change {r.delta_macro_f1_pp.mean():+.2f} pp; chronological graph variation ratio {ratio:.2f}; increased in {sum(r.delta_graph_variation>0)}/{len(r)} runs.")
    if contrast_summary is not None:
        for _,q in contrast_summary.iterrows():
            notes.append(f"{SCENARIOS[q.scenario]} / {q.config}: post-minus-pre gate mean {q['mean']:+.4f} ± {q.sd:.4f} across {q.n_runs} runs (descriptive contrast, not a physiological onset test).")
    for q in scenario_comparison:
        notes.append(f"{q['config']}: aerial-minus-ground mean gate {q['alpha_mean_aerial_minus_ground']:+.4f}; accuracy {q['accuracy_aerial_minus_ground']:+.2f} pp. Separately trained models; no participant pairing claimed.")
    if missing: notes.append("INCOMPLETE: "+str(len(missing))+" planned runs missing; do not treat as final.")
    (out/"interpretation_summary.txt").write_text("\n".join(notes)+"\n",encoding="utf-8")
    (out/"analysis_config.json").write_text(json.dumps(dict(mat_file=str(a.mat_file.resolve()),results_dir=str(root.resolve()),
        model=manifest["model"],mat_sha256=manifest["mat_sha256"],post_start=post_start,num_windows=w,missing=missing),indent=2))
    print("\n".join(notes)); print("Saved:",out.resolve())


if __name__=="__main__":
    main()

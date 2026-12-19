"""Recompute held-out FACED scores from saved paired arrays, never invented labels."""
import argparse
import csv
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("save_path",type=Path)
    p.add_argument("--expected-folds",type=int,default=10)
    a=p.parse_args()
    root=a.save_path/"test_predictions"
    files=sorted(root.glob("fold_*_trial_0.npz"))
    if len(files)!=a.expected_folds:
        raise SystemExit(f"Expected {a.expected_folds} completed folds, found {len(files)} in {root}")
    rows=[]
    for f in files:
        with np.load(f,allow_pickle=False) as d:
            y,pred=d["y_true"],d["y_pred"]
        if len(y)!=len(pred) or not np.isin(y,[0,1]).all() or not np.isin(pred,[0,1]).all() or len(set(y))!=2:
            raise ValueError(f"Not a complete binary prediction file: {f}")
        rows.append(dict(fold=int(f.stem.split("_")[1]),n=len(y),
             accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,average="macro",labels=[0,1],zero_division=0),
             positive_f1=f1_score(y,pred,average="binary",pos_label=1,zero_division=0),
             balanced_accuracy=balanced_accuracy_score(y,pred)))
    rows.sort(key=lambda x:x["fold"])
    if [r["fold"] for r in rows]!=list(range(a.expected_folds)):
        raise ValueError("Missing or unexpected fold identifiers")
    with (root/"fold_metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for k in ("accuracy","macro_f1","positive_f1","balanced_accuracy"):
        vals=np.asarray([r[k] for r in rows])
        print(f"{k}: {100*vals.mean():.2f} +/- {100*vals.std(ddof=0):.2f} %")
if __name__=="__main__":
    main()

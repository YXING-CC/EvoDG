"""Audit the actual labels in pre-existing outer folds, without training or torch."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.io import loadmat

def rows_for(path, scenarios):
    cells = loadmat(path)["Data_cell"]
    if cells.shape != (5, 1):
        raise ValueError(f"Expected 5x1 Data_cell, got {cells.shape}")
    for s in scenarios:
        off = 6 * (s - 1)
        for fold in range(1, 6):
            fold_cells = cells[fold-1, 0][0, :]
            counts = {}
            for split, i in (("outer_train", off), ("test", off+3)):
                x = fold_cells[i]
                y = np.asarray(fold_cells[i+2]).ravel()
                ind = np.asarray(fold_cells[i+1]).ravel()
                if x.dtype != object or x.size != y.size or not np.isin(y, [0, 1]).all() or y.size == 0:
                    raise ValueError(f"Invalid labels/data for {path}, scenario {s}, fold {fold}, {split}")
                n0, n1 = np.bincount(y.astype(int), minlength=2)
                # Segment IDs do NOT identify participants.
                bad_index = len(ind) != len(y) or not np.isin(ind, np.arange(1,11)).all()
                mismatch = None if bad_index else int(np.sum((ind >= 6) != y))
                counts[split] = dict(n=len(y), pre=int(n0), post=int(n1),
                    invalid_segment_indices=bad_index, index_label_mismatch=mismatch)
            train, test = counts["outer_train"], counts["test"]
            # Majority class determined from outer training labels only; tie -> pre.
            chosen = int(train["post"] > train["pre"])
            yield dict(dataset=path.stem, scenario=s, fold=fold,
                       **{f"train_{k}":v for k,v in train.items()},
                       **{f"test_{k}":v for k,v in test.items()},
                       outer_train_majority_class=chosen,
                       majority_test_acc=test["post" if chosen else "pre"]/test["n"],
                       majority_test_bacc=.5 if min(test["pre"], test["post"])>0 else None)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mat-file", type=Path, nargs="+", required=True)
    p.add_argument("--car-drone-ind", type=int,nargs="+",choices=[1,2],default=[1,2])
    p.add_argument("--output", type=Path,default=Path("results/data_audit.csv"))
    a=p.parse_args()
    rows=[r for path in a.mat_file for r in rows_for(path,a.car_drone_ind)]
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f"Saved {len(rows)} fold-count rows to {a.output}. No participant independence claim.")

if __name__=="__main__":
    main()

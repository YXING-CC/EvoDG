"""Controlled EvoDG ablations using the common validation-only training engine.

Place beside:
    EEGEvoDualGraphGRU.py
    EEGEvoDualGraphGRU_controlled_ablation_v2.py
    training_utils_validation.py
    dataloader_5folds_validation.py

Defaults match train_eeg_evo_dual_graph_validation.py --model EvoDG.
The matched factorial reference uses the existing branch-wise objective,
not the ordinary full objective. No test-selected checkpoints.
"""
from pathlib import Path
import argparse
import inspect
import json

import numpy as np
import torch
from torch import nn

import training_utils_validation as engine
import EEGEvoDualGraphGRU as original
import EEGEvoDualGraphGRU_controlled_ablation_v2 as controlled
from EEGEvoDualGraphGRU_controlled_ablation_v2 import (
    FACTORIAL, CHANNEL_GROUPS, ABLATION_MODEL_REGISTRY,
    build_ablation_model, controlled_loss,
)
from training_utils_validation import parser, run, sha, write_csv, write_json

GROUPS = {
    "channels": ("controlled_full", *CHANNEL_GROUPS),
    "views": ("controlled_full", "temporal_only", "frequency_only"),
    "factorial": FACTORIAL,
    "fusion": ("controlled_full", "mean_fusion_controlled"),
    "recurrence": ("controlled_full", "no_recurrence"),
}
METRICS = ("acc", "macro_f1", "bacc")


def bands_for(sfreq):
    return ((4, 8), (8, 13), (13, 25)) if sfreq == 50 else (
        (4, 8), (8, 13), (13, 30), (30, 45)
    )


def factory(name, a):
    m = build_ablation_model(
        model_key=name, input_dim=19, seq_len=100, num_classes=2,
        sfreq=a.sfreq, num_windows=a.num_windows,
        temporal_branch_dim=a.temporal_branch_dim, node_dim=a.node_dim,
        graph_hidden_dim=a.graph_hidden_dim, gru_hidden=a.gru_hidden,
        gru_layers=a.gru_layers, dropout=a.dropout, bidirectional=a.bidirectional,
        graph_topk=a.graph_topk, graph_temperature=a.graph_temperature,
        graph_geom_mix=a.graph_geom_mix, residual_scale=a.residual_scale,
        freq_bands=bands_for(a.sfreq), local_window_size=a.local_window_size,
        aux_loss_weight=a.aux_weight,
    )
    # Exactly the initialisation in the revised full-model trainer.
    for layer in m.modules():
        if isinstance(layer, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            nn.init.xavier_normal_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, (nn.LSTM, nn.GRU)):
            for key, p in layer.named_parameters():
                if "weight_ih" in key:
                    nn.init.xavier_normal_(p)
                elif "weight_hh" in key:
                    nn.init.orthogonal_(p)
                elif "bias" in key:
                    nn.init.zeros_(p)

    # Non-parameter metadata, used by the loss callback.
    m.ablation_loss_weights = dict(
        label_smoothing=a.label_smoothing, aux_weight=a.aux_weight,
        smooth_weight=a.smooth_weight,
        shared_weight=0.0 if name in FACTORIAL else a.shared_weight,
        residual_weight=a.residual_weight, geom_weight=a.geom_weight,
    )
    return m


def forward(name, model, x):
    return model(x)


def loss_fn(model, out, y):
    return controlled_loss(model=model, outputs=out, targets=y,
                           **model.ablation_loss_weights)


def optim_factory(model, a):
    opt = torch.optim.AdamW(model.parameters(), lr=a.learning_rate,
                            betas=(.9, .999), weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=a.num_epochs, eta_min=a.eta_min
    )
    return opt, sched


def parse_args(argv=None):
    p = parser(__doc__, "results/controlled_ablation_validation")
    p.add_argument("--models", nargs="+", choices=list(ABLATION_MODEL_REGISTRY))
    p.add_argument("--groups", nargs="+", choices=[*GROUPS, "all"])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--num-windows", type=int, default=10)
    p.add_argument("--temporal-branch-dim", type=int, default=8)
    p.add_argument("--node-dim", type=int, default=128)
    p.add_argument("--graph-hidden-dim", type=int, default=128)
    p.add_argument("--gru-hidden", type=int, default=128)
    p.add_argument("--gru-layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=.3)
    p.add_argument("--bidirectional", action=argparse.BooleanOptionalAction,
                   default=True)
    p.add_argument("--graph-topk", type=int, default=8)
    p.add_argument("--graph-temperature", type=float, default=.7)
    p.add_argument("--graph-geom-mix", type=float, default=.2)
    p.add_argument("--residual-scale", type=float, default=.5)
    p.add_argument("--local-window-size", type=int, default=20)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--eta-min", type=float, default=1e-5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--label-smoothing", type=float, default=.05)
    p.add_argument("--aux-weight", type=float, default=.30)
    p.add_argument("--smooth-weight", type=float, default=.10)
    p.add_argument("--shared-weight", type=float, default=.10)
    p.add_argument("--residual-weight", type=float, default=.02)
    p.add_argument("--geom-weight", type=float, default=.05)
    a = p.parse_args(argv)
    groups = a.groups or ([] if a.models else ["channels", "views", "factorial"])
    if "all" in groups:
        groups = list(GROUPS)
    names = list(dict.fromkeys([*(a.models or []),
                               *(k for g in groups for k in GROUPS[g])]))
    if not 1 <= a.graph_topk <= 19:
        p.error("--graph-topk must be 1..19")
    if not 1 < a.num_windows <= 100:
        p.error("--num-windows must be 2..100")
    if not 2 <= a.local_window_size <= 100:
        p.error("--local-window-size must be 2..100")
    if a.graph_temperature <= 0 or a.grad_clip <= 0:
        p.error("Graph temperature and gradient clipping must be positive")
    if not 0 <= a.graph_geom_mix <= 1 or not 0 <= a.dropout < 1:
        p.error("Invalid geometry mixing or dropout")
    if not 0 <= a.label_smoothing <= 1:
        p.error("Invalid label smoothing")
    if min(a.residual_scale, a.aux_weight, a.smooth_weight,
           a.shared_weight, a.residual_weight, a.geom_weight) < 0:
        p.error("Residual scale and loss weights must be nonnegative")
    if a.num_epochs < 1 or a.num_repeats < 1 or a.batch_size < 1:
        p.error("Epochs, repeats and batch size must be positive")
    if not 0 < a.val_fraction < 1 or a.gap < 0:
        p.error("Invalid validation fraction/gap")
    if len(set(a.folds)) != len(a.folds) or len(set(a.car_drone_ind)) != len(a.car_drone_ind):
        p.error("Duplicate folds/scenarios")
    # These are scheduling options only: must not affect a run signature.
    dry_run = a.dry_run
    del a.dry_run, a.groups
    a.models = names
    if a.device == "auto":
        a.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    return a, names, dry_run


def same_protocol(c1, c2):
    """Reject comparisons across different training settings, data or split."""
    keys = ("config", "data_sha256", "split", "code",
            "model_source_sha256", "torch_version", "seed",
            "scenario", "fold", "repeat")
    return all(c1.get(k) == c2.get(k) for k in keys)


def report_scenario(root, repeats):
    """Rebuild reports from completed fold files; no rerun or duplicate rows."""
    rows = []
    signatures = {}
    for name in ABLATION_MODEL_REGISTRY:
        for path in sorted((root / name).glob("repeat_*/fold_*/completed.json")):
            r = json.loads(path.read_text())
            c = json.loads((path.parent / "config.json").read_text())
            if r["model"] != name or c["model"] != name:
                raise ValueError(f"Unexpected model in {path}")
            key = (name, r["repeat"], r["fold"])
            if key in signatures:
                raise ValueError(f"Duplicate completed fold: {key}")
            rows.append(r)
            signatures[key] = c
    if not rows:
        return
    # All variants in one scenario directory must share one protocol, even
    # when they were launched separately with --groups or --models.
    first = next(iter(signatures.values()))
    for c in signatures.values():
        for k in ("config", "data_sha256", "code", "model_source_sha256",
                  "torch_version", "scenario"):
            if c[k] != first[k]:
                raise ValueError(f"Mixed protocols in {root}: {k}. Use a fresh output directory.")
    expected_repeats = int(first["config"]["num_repeats"])
    if repeats != expected_repeats:
        raise ValueError("Repeat count differs from completed results")
    expected = 5 * expected_repeats
    by_key = {(r["model"], r["repeat"], r["fold"]): r for r in rows}
    summary = []
    for name in ABLATION_MODEL_REGISTRY:
        subset = [r for r in rows if r["model"] == name]
        if not subset:
            continue
        rec = dict(model=name, completed_runs=len(subset),
                   expected_runs=expected, complete=len(subset) == expected)
        for metric in METRICS:
            values = [r[metric] for r in subset]
            fold_means = [np.mean([r[metric] for r in subset if r["fold"] == f])
                          for f in sorted({r["fold"] for r in subset})]
            rec[metric + "_mean_pct"] = float(100 * np.mean(values))
            rec[metric + "_sd_pct"] = float(100 * np.std(values, ddof=0))
            rec[metric + "_fold_mean_sd_pct"] = float(100 * np.std(fold_means, ddof=0))
        summary.append(rec)
    write_csv(root / "all_model_summary.csv", summary)
    write_csv(root / "all_fold_results.csv", rows)
    for group, keys in GROUPS.items():
        subset = [r for r in rows if r["model"] in keys]
        if not subset:
            continue
        dest = root / "group_reports" / group
        write_csv(dest / "fold_results.csv", subset)
        write_csv(dest / "summary.csv", [r for r in summary if r["model"] in keys])
        pairs = ([(FACTORIAL[0], FACTORIAL[1]), (FACTORIAL[0], FACTORIAL[2]),
                  (FACTORIAL[1], FACTORIAL[3]), (FACTORIAL[2], FACTORIAL[3])]
                 if group == "factorial" else [(keys[0], k) for k in keys[1:]])
        paired = []
        for ref, variant in pairs:
            for r in subset:
                if r["model"] != variant:
                    continue
                pair = (r["repeat"], r["fold"])
                a, b = (ref, *pair), (variant, *pair)
                if a not in by_key:
                    continue
                if not same_protocol(signatures[a], signatures[b]):
                    raise ValueError(f"Unmatched experiment: {a} vs {b}")
                c = by_key[a]
                paired.append(dict(control=ref, variant=variant,
                                   repeat=pair[0], fold=pair[1], seed=r["seed"],
                                   **{"delta_" + m + "_pp": 100*(c[m]-r[m])
                                      for m in METRICS}))
        write_csv(dest / "paired_differences.csv", paired)
        if group == "factorial":
            interactions = []
            for r in subset:
                if r["model"] != FACTORIAL[0]:
                    continue
                cell = [(k, r["repeat"], r["fold"]) for k in FACTORIAL]
                if not all(k in by_key for k in cell):
                    continue
                if not all(same_protocol(signatures[cell[0]], signatures[k]) for k in cell):
                    raise ValueError("Factorial cell protocol mismatch")
                row = dict(repeat=r["repeat"], fold=r["fold"], seed=r["seed"])
                for m in METRICS:
                    a,b,c,d = [by_key[k][m] for k in cell]
                    row["sharing_effect_"+m+"_pp"] = 50*((a-c)+(b-d))
                    row["recurrence_effect_"+m+"_pp"] = 50*((a-b)+(c-d))
                    row["interaction_"+m+"_pp"] = 100*((a-b)-(c-d))
                interactions.append(row)
            write_csv(dest / "factorial_effects.csv", interactions)
    write_json(root / "report_notes.json", dict(
        expected_runs_per_model=expected, metric_units="percent",
        paired_difference_units="percentage points (reference minus ablation)",
        summary_sd="Population SD; fold_mean_sd averages repeats within each fold first",
        factorial_reference="factorial_full, matched branch-wise regularisation",
        ordinary_reference="controlled_full",
        selection="maximum validation accuracy, earliest epoch on ties",
        participant_independence="Must verify participant boundaries outside MATLAB arrays",
    ))


def preflight(root, a):
    """Before training, reject reuse of an output directory with mixed settings."""
    excluded = ("resume", "audit_only", "output_dir", "folds", "car_drone_ind",
                "models", "model", "mat_file", "boundary_json")
    config = {k:v for k,v in vars(a).items() if k not in excluded}
    data_hash = sha(a.mat_file)
    code = {Path(p).name: sha(p) for p in (
        engine.__file__, inspect.getfile(engine.split_fold), inspect.getfile(factory)
    )}
    for scenario in a.car_drone_ind:
        for path in (root / f"scenario_{scenario}").glob("*/repeat_*/fold_*/config.json"):
            old = json.loads(path.read_text())
            checks = dict(config=config, data_sha256=data_hash, code=code,
                          model_source_sha256=a.controlled_model_sha256,
                          torch_version=str(torch.__version__))
            for k, v in checks.items():
                if old.get(k) != v:
                    raise ValueError(f"Existing experiment differs ({k}): {path}. "
                                     "Use the original settings or a new --output-dir.")


def main(argv=None):
    a, names, dry_run = parse_args(argv)
    print("Models:", ", ".join(names), flush=True)
    print("Frequency bands:", bands_for(a.sfreq), flush=True)
    print("Planned fold-runs:", len(names)*len(a.folds)*len(a.car_drone_ind)*a.num_repeats,
          "| Epochs per run:", a.num_epochs, flush=True)
    print("Checkpoint selection: validation accuracy; test only after training.", flush=True)
    if dry_run:
        return
    a.mat_file = str(Path(a.mat_file).resolve())
    # The common engine hashes the controlled subclass; include its parent
    # source as well so edited architecture cannot silently reuse checkpoints.
    a.original_model_sha256 = sha(inspect.getfile(original))
    a.controlled_model_sha256 = sha(inspect.getfile(controlled))
    root = Path(a.output_dir) / Path(a.mat_file).stem
    if not a.audit_only:
        preflight(root, a)
    try:
        run(a, names, factory, forward, loss_fn, optim_factory, clip=a.grad_clip)
    except BaseException:
        # Preserve the original training error; attempt reports for all folds
        # committed before interruption. The common engine saves each epoch.
        if not a.audit_only:
            for scenario in a.car_drone_ind:
                try:
                    report_scenario(root / f"scenario_{scenario}", a.num_repeats)
                except Exception as report_error:
                    print("Partial report warning:", report_error, flush=True)
        raise
    else:
        if not a.audit_only:
            for scenario in a.car_drone_ind:
                report_scenario(root / f"scenario_{scenario}", a.num_repeats)


if __name__ == "__main__":
    main()

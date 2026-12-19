# EvoDG — Evolving Dual-View Graph learning for EEG classification

Research implementation of the temporally evolving shared–specific graph and
node-level dual-view fusion model. This release reorganises the revised
experiments for binary pre-/post-hazard-cue EEG classification and a separate
FACED emotion-recognition benchmark. The task is discrimination of
cue-associated EEG states; it is not a direct measurement of situation
awareness or a validated online safety monitor.

## Repository layout

```text
EvoDG/
├── models/                        # full EvoDG, Lite, controlled variants, baselines
├── training/                      # validation-based training, split and checkpoint engine
├── experiments/
│   ├── controlled_ablations/      # channel masks, view, graph factorial, fusion, recurrence
│   ├── sensitivity/               # graph and FFT sensitivity (fixed final epoch)
│   ├── loss_analysis/             # objective weights, curves, gradient and graph diagnostics
│   ├── graph_evolution/           # M9 gate/order experiments and cue-relative analysis
│   └── sanity_checks/             # band power–SVM and shuffled-label control
├── faced/                         # separate EmT pipeline adapters and cost benchmark
├── Data/                         # place approved MAT exports here
├── scripts/                      # all-horizon launcher and class-count audit
├── docs/                         # data schema, provenance and release checks
├── tests/                        # synthetic data audit test
├── run.py
└── requirements.txt
```

## Installation

Python 3.10 or later is recommended. Use a PyTorch/CUDA installation compatible
with your GPU and torch-geometric, then install the common requirements:

```bash
python -m pip install -r requirements.txt
python run.py --help
```

The native EvoBrain backend additionally needs a CUDA-compatible mamba-ssm
installation. EISATC requires original helper modules not included in the
available source files (see [baseline dependencies](docs/BASELINES.md)).
The package was checked for Python syntax and audited using a synthetic MAT
fixture; full GPU training must be tested in the target environment.

## 1. Local dataset

Use the three processed MAT files described in [Data format](docs/DATA_FORMAT.md).
The intended outer protocol is five held-out participant groups. For the main
deep-learning comparisons, use 50 epochs, three seeds per fold, and choose
checkpoints by inner-validation accuracy. The outer test is evaluated after
selection. The default inner split is an ordered 20% suffix of the outer
training partition, not a verified participant-wise validation split without
additional boundary metadata.

Use the root launcher rather than moving modules or editing import paths.
Relative data/output paths are resolved from the repository root. Test the
partitions first:

```bash
python run.py train-evodg --model EvoDG --mat-file Data/spilit_full_loop.mat --car-drone-ind 1 2 --audit-only
```

One-fold smoke test (separate output path):
```bash
python run.py train-evodg --model EvoDG --mat-file Data/spilit_full_loop.mat --car-drone-ind 1 --folds 1 --num-repeats 1 --num-epochs 2 --batch-size 8 --device cuda:0 --output-dir results/smoke --resume
```

## 2. Main comparisons

Full EvoDG (not Lite):
```bash
python run.py train-evodg --model EvoDG --mat-file Data/spilit_full_loop.mat --interval 0-4s --car-drone-ind 1 2 --sfreq 50 --num-epochs 50 --num-repeats 3 --device cuda:0 --output-dir results/evodg --resume
```

All three time horizons, both scenarios:
```bash
bash scripts/run_all_horizons.sh train-evodg --device cuda:0
bash scripts/run_all_horizons.sh train-baselines --device cuda:0 --models LSTM BiLSTM GRU BiGRU EEGNet EmT EMOD DTFPNet EvoBrain
```
Once EISATC helpers are installed, add EISATC to the model list.
Set `BOUNDARY_DIR=/path/to/verified_cutoffs` before invoking the launcher
to pass a different verified boundary JSON for each MAT export.

## 3. Controlled ablations

```bash
bash scripts/run_all_horizons.sh ablate --device cuda:0
```

This runs one repeat per outer fold, using the revised validation procedure.
To run one group only, call:
```bash
python run.py ablate --groups factorial --mat-file Data/spilit_full_loop.mat --interval 0-4s --car-drone-ind 1 2 --num-epochs 50 --num-repeats 1 --device cuda:0 --output-dir results/ablations --resume
```
Groups: channels, views, factorial, fusion, recurrence. Channel masking
retains the architecture; the factorial comparison isolates shared–specific
decomposition and recurrence; mean fusion changes the fusion operation.
Compare with the corresponding matched full control, not the main-table
three-repeat mean. See [experiment guide](docs/EXPERIMENTS.md).

## 4. Supplementary experiments

The commands below reproduce the documented experiment designs, subject to
verification against the original run configurations. Use separate result
directories; never reuse test performance to tune a configuration.

**Graph sensitivity and FFT** (illustrative ground condition, 30 epochs, one
repeat, final checkpoint rather than validation-selected):
```bash
python run.py sensitivity --mat-file Data/spilit_full_loop.mat --car-drone-ind 1 --sfreq 50 --num-epochs 30 --num-repeats 1 --device cuda:0 --configs full W5 W20 topk4 topk12 rho025 rho100 tau03 tau10 geom_mix0 geom_mix04 geo_shared geo_branches --output-dir results/M8_sensitivity_car --resume
python run.py sensitivity --mat-file Data/spilit_full_loop.mat --car-drone-ind 1 --sfreq 50 --num-epochs 30 --num-repeats 1 --device cuda:0 --configs full --local-window-size 40 --output-dir results/FFT40 --resume
python run.py sensitivity --mat-file Data/spilit_full_loop.mat --car-drone-ind 1 --sfreq 50 --num-epochs 30 --num-repeats 1 --device cuda:0 --configs full --local-window-size 80 --output-dir results/FFT80 --resume
```

**Composite loss** (ground example, 50 epochs, one repeat, validation selected):
```bash
python run.py loss --mat-file Data/spilit_full_loop.mat --car-drone-ind 1 --sfreq 50 --num-epochs 50 --num-repeats 1 --device cuda:0 --output-dir results/loss_analysis --resume
python run.py collect-loss results/loss_analysis --output results/loss_analysis_for_paper.zip
```

**Graph recurrence / M9** (full EvoDG, both scenarios):
```bash
python run.py m9 --model EvoDG --mat-file Data/spilit_full_loop.mat --interval 0-4s --car-drone-ind 1 2 --configs full shuffled_windows --num-epochs 50 --num-repeats 1 --device cuda:0 --output-dir results/m9 --resume
python run.py event-aligned --mat-file Data/spilit_full_loop.mat --results-dir results/m9 --output-dir results/m9_event_aligned
```
Choose `--num-repeats 3` if repeating the M9 analysis across seeds; do not
mix results from different budgets. The cue-alignment stage uses the original
segment index and does not create participant identities. Verify timing
metadata and the specific horizon before interpreting cue effects.

**Sanity checks** (all horizons, both scenarios):
```bash
bash scripts/run_all_horizons.sh svm
bash scripts/run_all_horizons.sh shuffle --device cuda:0
```
SVM uses validation selection of C; it is deterministic given the partition.
The shuffled-label control uses the full EvoDG architecture with the training
labels permuted and original validation/test labels retained by default.
It cannot distinguish cue responses from fatigue, drift or elapsed time.

## 5. Public FACED benchmark

See [FACED instructions](faced/README.md) for the official EmT pipeline,
model adapters, binary-label verification, prediction metrics and
computational-cost measurements. EmT-FACED is run separately; it does not use
the 19-channel local pipeline.

## 6. Results and recovery

Completed local neural runs save fold metrics, best and latest checkpoints,
training/validation history, and paired held-out predictions into
experiment-specific folders. Use `--resume` with identical settings; don't
run concurrent jobs writing the same directory. Historical fixed-epoch
sensitivity skips completed folds, whereas revised engines can recover
committed epochs. Review `complete`, expected run counts and configuration
before reporting. Local summary metrics are fractions, not percentages;
the results contain both population SD across repeat-fold runs and SD across
seed-averaged folds. See [release checklist](docs/RELEASE_CHECKLIST.md) for
the distinction and other checks required before publication.

## Reproducibility and attribution

Original model and baseline notices are retained. For third-party source
provenance and dependencies see [BASELINES.md](docs/BASELINES.md). The
repository owner should confirm licences and permissions, add the approved
data-access instructions, citation and final paper reference before release.
No participant data, fabricated predictions, pre-trained weights or
unverified historical results are included.

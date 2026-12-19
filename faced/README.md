# Separate FACED benchmark (EmT-compatible adapters)

This directory is **not** a standalone FACED preprocessing implementation.
Use the official EmT repository: https://github.com/yi-ding-cs/EmT.
Record the upstream Git commit and its licence before distribution. Use a fresh
checkout specifically for this comparison; do not overwrite a working original.
The adapters take EmT's preprocessed rPSD tensor [B,16,32,7], not raw EEG.
The EMOD adapter is a randomly initialised, task-adapted architecture, not the
original 9-class EMOD pretrained model or its fine-tuning protocol.

## Install and run

From the EvoDG repository:
```bash
python faced/install_overlay.py /path/to/EmT/classification
python faced/install_overlay.py /path/to/EmT/classification --apply
```
The second command copies the adapters plus the adapted main, utils and
validation-selection trainer, backing up replaced files. Follow EmT's
official data preparation and dependency instructions.

```bash
cd /path/to/EmT/classification
python main-FACED.py --model EEGEvoDualGraphEmT --dataset FACED --num-class 2 --label-type V --data-path /path/to/FACED --gpu 0 --batch-size 128 --max-epoch 20 --save-path save/EvoDG_V
```
Use `--data-exist` only after preparing and verifying the corresponding data.
Change `--model` to `EmT`, `EMOD_EmT`, `DTFPNet_EmT` or `EvoBrain_EmT`,
and give each a different save path. Use explicit identical settings for all
models except practical memory limits and clearly report those differences.
The available upstream `leave_n_sub_out(n=12)` implementation produces ten
outer groups (9×12 + 15 participants for 123 participants), with an inner
class-wise 90:10 sample split. The `--fold-to-run` option does not necessarily
limit training in the upstream implementation. Check your upstream version.

**Confirm the label type before reproducing the paper.** The recovered
configuration and earlier terminal records use `V` (valence); the latest
manuscript draft says arousal. If arousal was actually used, pass
`--label-type A` and use the correct prepared cache. Do not infer label type
from accuracy. This is binary dimensional classification, not nine emotions.

The supplied utils defines Macro-F1; the historical FACED table's higher F1
values are consistent with positive-class F1, not Macro-F1. The release stores
both in separate per-fold JSON files and actual y_true/y_pred in NPZ files
under each save path. After all ten folds:
```bash
python /path/to/EvoDG/faced/summarise_predictions.py save/EvoDG_V
```
Report the verified metric definition. The corrected trainer saves the first
finite validation checkpoint and retains the earliest tie; it never chooses a
checkpoint using test accuracy. Only use trusted saved state dictionaries.
For EvoBrain the memory-safe adapter is supplied; the native backend requires
a compatible mamba-ssm install. Reference backend is for diagnostics, not an
interchangeable benchmark. A reduced batch size may be needed on 8 GB GPUs.
Avoid running parallel jobs with the same save path.

## Computational cost

From EvoDG:
```bash
python run.py benchmark-faced --project-dir /path/to/EmT/classification --device cuda:0 --models EvoDG EmT EMOD DTFPNet EvoBrain --output-dir results/benchmark_emt_faced
```
The benchmark records parameters, timing and partial FLOP estimates. Partial
FLOPs are not total FLOPs and omit unsupported operations; hardware and batch
size must be reported. Latency refers to model inference, not full online EEG
preprocessing and acquisition.

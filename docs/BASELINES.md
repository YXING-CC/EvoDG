# Baseline implementation and dependencies

The local model factory is in `training/train_loop_validation.py`.
LSTM, BiLSTM, GRU, BiGRU, EEGNet, EISATC, EmT, EMOD, DTFPNet and EvoBrain
are selected by exact CLI names. The full EvoDG model is trained separately
with its original composite objective. The reference configuration is in
each factory and the per-run configuration files.

| Baseline | Source/configuration |
|---|---|
| LSTM/BiLSTM/GRU/BiGRU | PyTorch recurrent modules, two layers, hidden size 64, binary head |
| EEGNet | Adapted temporal/depthwise/separable convolution model |
| EISATC | Supplied adapted EISATC model; original utilities required (see below) |
| EmT | Adapted public architecture; [1,2] graph depths, four Transformer layers, Chebyshev, 19×1 node features |
| EMOD | Adapted architecture, embedding 64, two layers, eight heads, trained from scratch |
| DTFPNet | Adaptation of DTFPNet-DAAC (https://anonymous.4open.science/r/DTFPNet-DAAC/README.md) |
| EvoBrain | Adaptation of https://github.com/Kotoge/EvoBrain, native Mamba preferred |
| SVM | Welch band-power features, training-only StandardScaler + SVC; C chosen by validation |
| Shuffle | Same EvoDG model/training schedule, randomly permuted training labels; original validation/test labels by default |

Missing EISATC dependencies: `EISATC_TemInc_util.py`,
`EISATC_CNNMHAS_util.py`, `EISATC_util.py`, `EISATC_TCN_util.py` from the
original implementation and the existing `torchstat` import. Retrieve the
exact versions used in the experiments and put them in `models/`. No
replacement implementations were invented. Until then, explicitly omit
EISATC from `--models`. Retain all original third-party notices. The
available EISATC model has an Apache-2.0 notice; ensure its helpers and all
other adaptations are redistributed under compatible permissions.

Native EvoBrain requires CUDA-compatible mamba-ssm and its dependencies.
`--evobrain-backend reference` is a slow diagnostic fallback; do not mix
its runtime or accuracy with native results without disclosure.
The baseline and EvoDG optimisers differ as in the recovered implementation:
Adam for ordinary baselines and AdamW with cosine scheduling for EvoDG.
Do not claim a uniform optimiser or an exhaustive tuning search. Document
actual search ranges and budgets in the paper; the code alone cannot establish
historical tuning decisions.

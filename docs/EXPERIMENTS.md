# Experiment guide

| Study | Script / command | Comparison or output |
|---|---|---|
| Main local results | train-evodg, train-baselines | 2 scenarios × 3 horizons × 5 folds × 3 seeds; validation selected |
| Channel importance | ablate --groups channels | Same node count, mask regional electrodes; compare to controlled_full |
| Temporal/spectral representation | ablate --groups views | temporal_only / frequency_only vs controlled_full |
| Shared–specific decomposition and evolution | ablate --groups factorial | 2×2 shared vs independent, evolving vs non-recurrent; matched factorial objective |
| Fusion | ablate --groups fusion | mean_fusion_controlled vs controlled_full |
| Recurrence | ablate --groups recurrence | no_recurrence vs controlled_full |
| Graph hyperparameters | sensitivity | W, top-k, rho, tau, geometry mix and geometry-loss application; exemplar ground study, 30 epochs, final checkpoint, one repeat |
| FFT design | sensitivity --local-window-size 40 / 80 | 20/40/80 samples at 50 Hz; FFT bin spacings 2.5/1.25/0.625 Hz; other model settings fixed |
| Composite objective | loss | one-at-a-time weights; raw/weighted loss curves, sampled gradient cosine/magnitude, graph evolution |
| Recursive gate | m9 | full vs shuffled_windows; fixed_gate / no_smoothness optional; inference perturbation separate from retraining comparison |
| Cue-relative analysis | event-aligned | uses segment-time indices and recorded held-out gates; no participant IDs inferred |
| Negative control | shuffle | shuffle training labels, unchanged EEG and held-out true labels |
| Conventional classifier | svm | Welch band power + scaled SVM, C grid 0.1/1/10 unless explicitly changed |
| Cost evaluation | benchmark-faced | params, partial FLOPs, per-sample and training-step latency, memory |

Controlled ablations are **single-repeat**, and within-block reference scores
can differ from the three-repeat main results. The factorial full uses a
matched objective to keep loss definitions comparable. This is not a promise
that all interventions reduce accuracy; retain all observed outcomes.

At 50 Hz, the default spectral estimator uses a 20-sample Hann window,
reflection padding and an unpadded real FFT at each sample position.
Band values use sums of squared magnitudes, log absolute and relative power
features rather than high-resolution PSD estimates. Longer windows improve
bin spacing at the expense of temporal localisation; do not claim narrow-band
physiological fidelity solely from the classification sensitivity results.

Loss sensitivity and gradient analysis are descriptive diagnostics, not a
proof that gradient conflicts never occur. Model attention and learned graphs
are model-dependent scalp-channel representations, not neurophysiological
connectivity or cortical source estimates.

## Historical protocol distinction
The sensitivity script uses the original outer training subset without an
inner validation split and evaluates the last epoch only (no test-based
checkpoint choice). The historical config used a single 30-epoch run and
ground scenario 1, as in the recovered run_config. This archive deliberately
keeps this experiment distinct rather than changing the previous protocol
and calling the resulting values equivalent. To evaluate sensitivity under
the revised main protocol, a new validation-based rerun is required.

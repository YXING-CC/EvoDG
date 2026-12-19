# Migration audit and author checks before publication

The public GitHub tree could not be retrieved during preparation (web retrieval
failed and git HTTPS access failed certificate validation). This is a
source-level migration of available previously generated scripts, not a
verified line-by-line comparison against the live remote. Do not blindly
delete unrelated source or original licences when uploading.

## High-priority issues

1. **Checkpoint selection.** Retire old local trainers that used the maximum
   test accuracy. The revised training engine reserves validation inside the
   outer training split, uses strictly higher validation accuracy (earliest
   tie), and evaluates the held-out fold after selection. Results from the
   two protocols should not be mixed. Sensitivity/FFT is a distinctly
   historical fixed-final-epoch protocol, not test-selected.
2. **Partition provenance.** Ordered 20% suffix is not a participant ID
   split. Supply verified participant boundaries or disclose that the
   participant-level inner independence cannot be established.
   Record original participant group allocations without releasing sensitive
   data. Exact duplicate detection is not a full leakage audit.
3. **Aggregation mismatch.** The current manuscript Section 5.1 describes
   averaging seeds within fold then reporting SD across five fold means.
   The trainer records both `acc_sd` (population SD of all repeat-fold
   runs) and `acc_fold_mean_sd` (population SD of fold means), and analogous
   F1/BACC fields. Use the statistic actually used in Tables 1–2 and label
   it precisely. For three complete seeds per fold the mean is the same,
   but the SD usually is not. Do not pick the best seed. The 15 runs are not
   independent statistical observations. Ablation studies use one repeat,
   not three, as indicated in their table captions. SVM is deterministic
   given the split/grid; it fits once per fold rather than three neural seeds.
4. **FACED discrepancy.** The recovered main script and historical logs
   default to valence (V); draft Section 5.5 says arousal. Verify actual
   data/cache labels. Historical F1 may be positive-class F1; the supplied
   revised utils calls Macro-F1. The old Table 7 cannot be reproduced simply
   by relabelling old values. The new overlay logs both from actual predictions.
5. **Architecture identity.** Full EvoDG and Lite are distinct.
   In the recovered local trainer, the default is Lite; commands for the
   manuscript explicitly select full EvoDG. Check the model identity stored
   in original revised run configurations before associating results with
   either variant. Controlled factorial full has its own matched loss and
   should be compared within its own block.
6. **Code provenance.** Keep all licences/attributions, confirm permission
   for third-party adaptations and the upstream EmT base files; add the
   repository's intended licence after author approval. Restore the original
   EISATC utility files before publishing an all-baseline reproduction claim.
   No licence is invented here.
7. **Repository link.** The latest supplied manuscript front matter has
   `EvoGD` in the URL, while the user-supplied repository path is `EvoDG`.
   Correct the typographical discrepancy and verify the final URL.
8. **Confusion matrices and class counts.** Only plot held-out predictions
   against their actual labels. The added audit produces genuine fold label
   counts and a training-majority reference; no synthetic prediction
   generation is included. Do not infer alert-related separability or
   cognitive processes from precision alone, or manufacture missing results.

## Upload workflow

- Back up/tag the historical public version before changing the default branch.
- Unzip this package and merge its root contents into a new local branch,
  preserving original licences, data-access information and any relevant
  preprocessing not in this bundle. Do not keep conflicting old training
  scripts as the recommended reproduction entry points.
- Run `python run.py --help`, `python -m compileall -q models training experiments faced scripts tests`,
  and `python tests/test_data_audit.py`. After installing PyTorch, perform
  single-fold smoke tests on approved data; compare model parameter counts,
  saved configurations and metrics with archived experiments.
- Confirm data permissions; do not upload the MAT files, checkpoints,
  experiment results containing labels/IDs, or raw participant recordings
  unintentionally. Add an approved data-access link and citation once final.
- Verify all baseline dependencies, GPU compatibility, and the actual
  upstream revision. Publish only after end-to-end checking. This archive
  does not include fresh trained weights, participant data, or a full
  upstream EmT checkout.

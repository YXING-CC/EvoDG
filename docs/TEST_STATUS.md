# Release package validation

- Python syntax compilation: passed for all packaged Python files.
- Root command launcher and data-audit CLI help: passed.
- Synthetic 5-fold, two-scenario MAT data audit: passed.
- Loss-analysis dry run (configuration enumeration): passed.
- Event-aligned and FACED helper CLI help: passed.
- Shell launcher syntax: passed.
- FACED metric summariser: passed on synthetic paired predictions, including
  an example where positive-class F1 differs from Macro-F1 and accuracy.
- Full model forward/training and GPU timings: not executed in this
  environment (PyTorch is unavailable). Install dependencies and run
  smoke tests in the target environment before publishing.
- EISATC helpers: not provided in available sources.
- No private participant data, trained checkpoint, or archived experimental
  result is bundled. Synthetic arrays are only generated inside tests.
- Original main trainer/model/loss/ablation logic preserved. New release-only
  changes are the directory launcher, documentation, audit and test
  scripts, FACED overlay installation, FACED GPU index/path handling and
  saved held-out prediction metrics. The FACED checkpoint loading uses
  weights-only state dictionaries. No new results are claimed.

# Local dataset and partitions

Three MAT exports correspond to 0–4 s, 4–8 s and 8–12 s, respectively:
`spilit_full_loop.mat`, `spilit_long_loop.mat`, `spilit_longer_loop.mat`.
Keep the historical spelling so existing scripts work. The expected MATLAB
variable is `Data_cell`, a 5×1 cell array, each cell containing a 1×26 cell row.
The active binary classification task uses these **zero-based Python cell
positions** (one-based folds on the CLI):

| Scenario | Train EEG | Train segment index | Train labels | Test EEG | Test segment index | Test labels |
|---|---:|---:|---:|---:|---:|---:|
| 1 Ground | 0 | 1 | 2 | 3 | 4 | 5 |
| 2 Aerial | 6 | 7 | 8 | 9 | 10 | 11 |

EEG consists of individual [100,19] matrices: 2 s at 50 Hz, with overlapping
segments extracted at 0.5 s stride. Labels 0 (pre-cue) and 1 (post-cue) refer
to the auditory-cue-associated state, not measured Endsley situation awareness.
Segment indices 1–5 and 6–10 identify pre/post segment positions, not people.
Verify the electrode ordering against the full model's CGX_CHANNEL_NAMES list.

There are five **predefined outer partitions**, intended to hold out
participant groups. The loader does not create new participant partitions.
The last 20% of each outer training partition is used as validation by
default; the outer test partition remains unchanged. Without verified
participant IDs, neither ordering nor a gap proves inner participant
independence. Do not claim it has been verified by the loader. If original
participant boundaries are available, supply an independently verified JSON
mapping scenario -> fold -> number of rows before the validation suffix.
Use a different JSON per MAT file. For example, the schema (illustrative
values only, not actual cutoffs) is:

```json
{"1":{"1":544,"2":544,"3":544,"4":544,"5":544},"2":{"1":520,"2":520,"3":520,"4":520,"5":520}}
```
The audit checks exact repeated matrices across partitions, not partially
overlapping samples or group membership. Record preprocessing parameters and
ensure no test statistics were used. Never alter labels to meet a desired
classification rate.

Inspect actual class counts by fold and interval:
```bash
python run.py audit-data --mat-file Data/spilit_full_loop.mat Data/spilit_long_loop.mat Data/spilit_longer_loop.mat
python run.py train-evodg --model EvoDG --mat-file Data/spilit_full_loop.mat --car-drone-ind 1 2 --audit-only
```
The first audit includes a simple majority-class accuracy using the outer
training majority (not optimised on held-out labels); it is an additional
descriptive audit, not one of the originally reported trained classifiers.
Different interval counts may arise from excluded or incomplete trials;
verify counts against the actual MAT files before attributing discrepancies.

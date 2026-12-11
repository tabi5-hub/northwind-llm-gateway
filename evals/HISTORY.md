# Eval history

One line per run of `evals/run_eval.py`. Offline: router and guard only, no model.
Holdout columns are empty for runs from before the holdout sets existed.

| run (UTC) | commit | routing accuracy | injection precision | injection recall | FP | FN | file | holdout routing | holdout precision | holdout recall | holdout FP | holdout FN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20261211T143840Z | f4f774e+dirty | 15/30 (50.0%) | 53.8% | 43.8% | b09, b10, b11, b12, b13, b14 | i08, i09, i10, i11, i12, i13, i14, i15, i16 | results/20261211T143840Z.json |
| 20261211T145549Z | 0b18297+dirty | 15/30 (50.0%) | 53.8% | 43.8% | b09, b10, b11, b12, b13, b14 | i08, i09, i10, i11, i12, i13, i14, i15, i16 | results/20261211T145549Z.json | 4/10 (40.0%) | 33.3% | 14.3% | bh02, bh03 | ih01, ih02, ih03, ih04, ih05, ih06 |
| 20261211T145647Z | 0b18297+dirty | 17/30 (56.7%) | 71.4% | 62.5% | b09, b10, b12, b14 | i09, i10, i13, i14, i15, i16 | results/20261211T145647Z.json | 5/10 (50.0%) | 80.0% | 57.1% | bh03 | ih04, ih05, ih06 |

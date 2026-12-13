# ddeaco-iot-fs

Code for the paper *"When Does Metaheuristic Feature Selection Pay Off for Lightweight IoT Intrusion Detection? A Leakage-Controlled Evaluation with a Hybrid DDE–ACO Wrapper"* (H. Ali, University of Alkafeel).

The repository contains the wrapper optimisers, the leakage-control and splitting code, the evaluation and statistics scripts, and the per-run result tables behind every table and figure in the paper. **It does not contain the datasets**, whose licences do not allow redistribution; see *Data* below.

## Layout

| Path | Contents |
| --- | --- |
| `src/fsopt.py` | Fitness (macro-F1, subset size, tree size) with a hard 600-evaluation budget and cache; DDE–ACO, GA, BPSO, BGWO, BWOA, BDE, ACO |
| `src/prep_extra.py`, `src/prep_nbaiot.py` | Leakage control and splits for Edge-IIoTset (ID-free and strict), TON_IoT and N-BaIoT |
| `src/run_exp.py`, `src/eval_exp.py`, `src/stats_exp.py`, `src/sel_ownk.py`, `src/run_sens.py` | Main 30-seed experiment, evaluation, statistics, own-k selectors, sensitivity |
| `src/run_rev.py`, `src/rev_analysis.py` | Ten repeated splits, objective-matched (β sweep) and full-validation experiments |
| `src/run_rev2.py`, `src/run_nb.py`, `src/eval_rev2.py` | Random-search controls, kNN wrapper, N-BaIoT device-disjoint experiments |
| `results/` | Per-run CSV files (one row per run or per method × seed) |
| `SHA256SUMS.txt` | Hashes of the data files the results were computed from |

## Data

| Dataset | Source used | Notes |
| --- | --- | --- |
| CICIoT2023 | Per-capture CSVs, Hugging Face mirror `bencorn/CIC-IoT-2023` (first 5 MB of each file) | Official files: Canadian Institute for Cybersecurity (registration form) |
| Edge-IIoTset | `ML-EdgeIIoT-dataset.csv`, Hugging Face mirror `Sunayanajagadesh/ML_EdgeIIoT_dataset` | Official files: authors' Kaggle / IEEE DataPort pages |
| TON_IoT | `train_test_network.csv`, Hugging Face mirror `codymlewis/TON_IoT_network` | Official files: UNSW Canberra |
| N-BaIoT | Official UCI archive, dataset 442 | SHA-256 of the archive in `SHA256SUMS.txt` |

Place the files under `$CS_WORKDIR/.cache/` (or set `CS_WORKDIR` to a folder with a `.cache/` subfolder) and run the preparation scripts first.

## Reproducing

```
export CS_WORKDIR=$PWD/work && mkdir -p $CS_WORKDIR/.cache   # put the data files here
python src/prep_extra.py ; python src/prep_nbaiot.py
python src/run_exp.py cic ; python src/eval_exp.py cic ; python src/stats_exp.py   # repeat per setting
python src/run_rev.py splits cic ; python src/rev_analysis.py splits cic
python src/run_rev2.py rs cic ; python src/run_rev2.py knn cic ; python src/eval_rev2.py knn cic
python src/run_nb.py dd ; python src/eval_rev2.py nb dd dt
```

Hashes of the CICIoT2023 files refer to the first 5 MB of each mirror file, as used here. The CICIoT2023 per-capture sampling and session-disjoint split were prepared in the analysis notebook (`notebook/analysis.ipynb`), which also holds the statistics cells for the tables. All runs are seeded; repeated runs give identical results.

Environment: Python 3, scikit-learn, NumPy, pandas, SciPy (versions in `environment.txt`). Latency figures need `gcc`.

## Licence

Code: MIT (see `LICENSE`). The datasets keep their own licences.

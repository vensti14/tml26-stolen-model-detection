# TML2026 Assignment 2 — Stolen Model Detection

Detect which of 360 suspect CIFAR ResNet-18 models were stolen from a target
model. Score per suspect is continuous; evaluated by TPR@5%FPR.

## Reproduce the best leaderboard result

Run on the Saarland HPC cluster (GPU needed for step 2).

1. **Download data** (login node): fetch target + 360 suspects + CIFAR-100 into
   `~/tml26_task2/` (target_model/, suspect_models/, data/). See `download_data.sh`.
2. **Extract logits** (GPU job): `extract_features_v4.py` caches float32 logits
   for every model on 1500 clean CIFAR-100 test images + 1500 PGD adversarial
   images (eps=8/255, step=2/255, 10 steps) → writes `logits_v4.npz` and
   `signals_v4.json`.
3. **Build submission** (CPU): `python3 combine_score_v7.py` → `submission.csv`.
4. **Submit**: set `API_KEY` and `FILE_PATH` in `submission.py`, then `python3 submission.py`.

## Files
- `download_data.sh` — fetch models + data
- `extract_features_v4.py` — GPU: cache logits/signals
- `combine_score_v7.py` — CPU: compute scores → submission.csv
- `submission.py` — upload to leaderboard
- `submission_7.csv` — our best submission

Note: large artifacts (`*.npz`, `*.safetensors`, model folders, `data/`) are not committed.
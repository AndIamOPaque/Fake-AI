"""
prepare_splits.py
-----------------
Creates train/dev/eval splits from the extracted_features CSV.

Rules:
  - 70 / 15 / 15 overall split
  - Bonafide: ~50 train, 10 dev, 10 eval
  - Spoof: proportional fill of each split
  - Stratified and reproducible (seed=42)

Output:
  - metadata_split.csv   (original CSV + new 'split' column)
"""

import pandas as pd
import numpy as np
from pathlib import Path

SEED = 42
rng  = np.random.default_rng(SEED)

INPUT_CSV  = "C:\\Users\\Krish\\Documents\\dataset\\src\\eda_plots\\extracted_features.csv"       # your original CSV path — edit if needed
OUTPUT_CSV = "./eda_plots/metadata_split.csv"

df = pd.read_csv(INPUT_CSV)

# Drop the original split column (eval/progress/hidden_track) — we rebuild it
if "split" in df.columns:
    df = df.drop(columns=["split"])

bonafide = df[df["label"] == "bonafide"].copy()
spoof    = df[df["label"] == "spoof"].copy()

print(f"Total: {len(df)}  |  bonafide={len(bonafide)}  spoof={len(spoof)}")

# ── Bonafide split: 50 train / 10 dev / 10 eval ─────────────────────────────
bon_idx = rng.permutation(len(bonafide))
bon_train = bonafide.iloc[bon_idx[:50]]
bon_dev   = bonafide.iloc[bon_idx[50:60]]
bon_eval  = bonafide.iloc[bon_idx[60:70]]

# ── Spoof split: 70/15/15 of remaining ──────────────────────────────────────
n_spoof       = len(spoof)
n_spoof_train = int(n_spoof * 0.70)
n_spoof_dev   = int(n_spoof * 0.15)
n_spoof_eval  = n_spoof - n_spoof_train - n_spoof_dev

spo_idx = rng.permutation(n_spoof)
spo_train = spoof.iloc[spo_idx[:n_spoof_train]]
spo_dev   = spoof.iloc[spo_idx[n_spoof_train:n_spoof_train + n_spoof_dev]]
spo_eval  = spoof.iloc[spo_idx[n_spoof_train + n_spoof_dev:]]

# ── Assign split labels ──────────────────────────────────────────────────────
frames = []
for subset, label in [
    (bon_train, "train"), (bon_dev, "dev"), (bon_eval, "eval"),
    (spo_train, "train"), (spo_dev, "dev"), (spo_eval, "eval"),
]:
    s = subset.copy()
    s["split"] = label
    frames.append(s)

out = pd.concat(frames).sample(frac=1, random_state=SEED).reset_index(drop=True)
out.to_csv(OUTPUT_CSV, index=False)

# ── Summary ──────────────────────────────────────────────────────────────────
print("\n=== Split Summary ===")
summary = out.groupby(["split", "label"]).size().unstack(fill_value=0)
print(summary)
print(f"\nSaved to: {OUTPUT_CSV}")
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

OUTPUT = "C:\\Users\\Krish\\Documents\\dataset\\src\\eda_plots"
import os; os.makedirs(OUTPUT, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0f0f0f",
    "axes.facecolor":   "#1a1a1a",
    "axes.edgecolor":   "#444",
    "axes.labelcolor":  "#ccc",
    "axes.grid":        True,
    "grid.alpha":       0.2,
    "grid.color":       "#444",
    "xtick.color":      "#aaa",
    "ytick.color":      "#aaa",
    "text.color":       "#eee",
    "font.size":        10,
    "legend.facecolor": "#222",
    "legend.edgecolor": "#555",
})

PALETTE = {"bonafide": "#00BFFF", "spoof": "#FF4444"}
CB = "#00BFFF"; CS = "#FF4444"

df = pd.read_csv("C:\\Users\\Krish\\Documents\\dataset\\src\\eda_plots\\extracted_features.csv")
print(f"Loaded: {df.shape}  |  Labels: {df['label'].value_counts().to_dict()}")

feature_cols = [c for c in df.columns if c not in ("filename", "label", "split")]
bonafide = df[df["label"] == "bonafide"]
spoof    = df[df["label"] == "spoof"]

# ─────────────────────────────────────────────────────────────────
# PLOT 1 — Class distribution + imbalance warning
# ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.patch.set_facecolor("#0f0f0f")
fig.suptitle("Dataset Overview", fontsize=14, fontweight="bold", color="#fff", y=1.01)

counts = df["label"].value_counts()
bars = axes[0].bar(counts.index, counts.values,
                   color=[PALETTE[l] for l in counts.index],
                   edgecolor="#0f0f0f", linewidth=1.5, width=0.5)
for bar, v in zip(bars, counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, v + 10, str(v),
                 ha="center", fontweight="bold", color="#fff", fontsize=12)
axes[0].set_title("Class Distribution", color="#fff")
axes[0].set_ylabel("Count", color="#ccc")
ratio = counts.max() / counts.min()
axes[0].text(0.5, 0.7, f"Imbalance ratio\n{ratio:.0f}:1", transform=axes[0].transAxes,
             ha="center", fontsize=13, color="#FF9800", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#222", edgecolor="#FF9800"))

if "split" in df.columns:
    split_counts = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    split_counts.plot(kind="bar", ax=axes[1],
                      color=[CB, CS], edgecolor="#0f0f0f", rot=0)
    axes[1].set_title("Distribution per Split", color="#fff")
    axes[1].set_ylabel("Count", color="#ccc")
    axes[1].legend(title="Label", title_fontsize=9)

plt.tight_layout()
plt.savefig(f"{OUTPUT}/01_class_distribution.png", dpi=150, bbox_inches="tight",
            facecolor="#0f0f0f")
plt.close()
print("✓ Plot 1 done")

# ─────────────────────────────────────────────────────────────────
# COHEN'S D for all features (do this early — drives everything)
# ─────────────────────────────────────────────────────────────────
def cohens_d(col):
    b = df[df["label"]=="bonafide"][col].dropna().values
    s = df[df["label"]=="spoof"][col].dropna().values
    pooled = np.sqrt((b.std()**2 + s.std()**2) / 2 + 1e-12)
    return abs(b.mean() - s.mean()) / pooled

cd = pd.Series({c: cohens_d(c) for c in feature_cols}).sort_values(ascending=False)
print("Top 10 by Cohen's d:\n", cd.head(10))

# ─────────────────────────────────────────────────────────────────
# PLOT 2 — Cohen's d: ALL features ranked
# ─────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 10))
fig.patch.set_facecolor("#0f0f0f")

top = cd.head(30)
colors = ["#F44336" if d >= 0.8 else "#FF9800" if d >= 0.5 else "#4CAF50"
          for d in top.values]
bars = ax.barh(range(len(top)), top.values[::-1].tolist()[::-1],
               color=list(reversed(colors)), edgecolor="#0f0f0f", height=0.7)

# Reverse order so highest is at top
ax.set_yticks(range(len(top)))
ax.set_yticklabels(top.index, fontsize=9)
ax.invert_yaxis()

ax.axvline(0.8, color="#F44336", linestyle="--", linewidth=1.2, alpha=0.8, label="Large (d≥0.8)")
ax.axvline(0.5, color="#FF9800", linestyle="--", linewidth=1.2, alpha=0.8, label="Medium (d≥0.5)")
ax.axvline(0.2, color="#4CAF50", linestyle="--", linewidth=1.2, alpha=0.8, label="Small (d≥0.2)")

for i, (feat, val) in enumerate(top.items()):
    ax.text(val + 0.01, i, f"{val:.3f}", va="center", fontsize=8, color="#ccc")

ax.set_xlabel("Cohen's d  (effect size — higher = more discriminative)", color="#ccc")
ax.set_title("Feature Discrimination Power — Top 30 Features\n(Cohen's d: bonafide vs spoof)",
             color="#fff", fontsize=13, fontweight="bold")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(f"{OUTPUT}/02_cohens_d_ranking.png", dpi=150, bbox_inches="tight",
            facecolor="#0f0f0f")
plt.close()
print("✓ Plot 2 done")

# ─────────────────────────────────────────────────────────────────
# PLOT 3 — KDE: 8 critical features (one per flowchart branch)
# ─────────────────────────────────────────────────────────────────
critical = [
    ("centroid_mean",   "Spectral Centroid (Hz)",      "Compression / Spectral"),
    ("flux_mean",       "Spectral Flux (onset str.)",  "Compression / Spectral"),
    ("flatness_mean",   "Spectral Flatness",           "Spectral / Cepstral"),
    ("zcr_std",         "ZCR Std Dev",                 "Prosody / Temporal"),
    ("jitter",          "F0 Jitter",                   "Prosody / Temporal"),
    ("shimmer",         "F0 Shimmer",                  "Prosody / Temporal"),
    ("group_delay_var", "Group Delay Variance",        "Compression Layer"),
    ("noise_floor",     "Noise Floor (RMS)",           "Prosody / Temporal"),
    ("snr_estimate",    "SNR Estimate (dB)",           "Prosody / Temporal"),
    ("bandwidth_mean",  "Spectral Bandwidth (Hz)",     "Spectral / Cepstral"),
    ("f0_std",          "F0 Std Dev",                  "Prosody / Temporal"),
    ("zcr_mean",        "ZCR Mean",                    "Prosody / Temporal"),
]

fig, axes = plt.subplots(3, 4, figsize=(20, 13))
fig.patch.set_facecolor("#0f0f0f")
fig.suptitle("KDE Feature Distributions — Bonafide vs Spoof\n(shaded = density overlap, less overlap = better discriminator)",
             fontsize=13, fontweight="bold", color="#fff", y=1.01)

for ax, (feat, xlabel, branch) in zip(axes.flat, critical):
    for label, color in PALETTE.items():
        subset = df[df["label"] == label][feat].dropna()
        # clip extreme outliers for better viz
        p1, p99 = np.percentile(subset, 1), np.percentile(subset, 99)
        subset = subset.clip(p1, p99)
        sns.kdeplot(subset, ax=ax, label=f"{label} (n={len(subset)})",
                    color=color, fill=True, alpha=0.25, linewidth=2)
    d_val = cd.get(feat, 0)
    tier = "🔴 Large" if d_val >= 0.8 else "🟠 Medium" if d_val >= 0.5 else "🟢 Small"
    ax.set_title(f"{xlabel}\n[{branch}]  d={d_val:.3f} {tier}", fontsize=8.5, color="#ddd")
    ax.set_xlabel("", fontsize=8)
    ax.set_yticks([])
    ax.legend(fontsize=7)

plt.tight_layout()
plt.savefig(f"{OUTPUT}/03_kde_critical_features.png", dpi=150, bbox_inches="tight",
            facecolor="#0f0f0f")
plt.close()
print("✓ Plot 3 done")

# ─────────────────────────────────────────────────────────────────
# PLOT 4 — MFCC vs LFCC mean profiles
# ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(17, 6))
fig.patch.set_facecolor("#0f0f0f")
fig.suptitle("MFCC vs LFCC Coefficient Profiles\n(divergence = model should prefer LFCC for compressed audio)",
             fontsize=12, fontweight="bold", color="#fff")

for ax, (prefix, n, title, note) in zip(axes, [
    ("mfcc", 13, "MFCC (Mel scale)", "Mel scale compresses high freqs — misses codec artifacts"),
    ("lfcc", 20, "LFCC (Linear scale)", "Linear scale: equal weight across all freqs — catches TTS artifacts"),
]):
    for label, color in PALETTE.items():
        sub = df[df["label"] == label]
        means = [sub[f"{prefix}_{i}_mean"].mean() for i in range(n)]
        # std across samples (not within-file std)
        errs  = [sub[f"{prefix}_{i}_mean"].std() for i in range(n)]
        xs = np.arange(n)
        ax.plot(xs, means, label=label, color=color, linewidth=2.2,
                marker="o", markersize=5, zorder=3)
        ax.fill_between(xs,
                        np.array(means) - np.array(errs),
                        np.array(means) + np.array(errs),
                        color=color, alpha=0.15)
    ax.set_title(f"{title}\n{note}", fontsize=9.5, color="#ddd")
    ax.set_xlabel("Coefficient Index", color="#ccc")
    ax.set_ylabel("Mean Value (across dataset)", color="#ccc")
    ax.legend(fontsize=9)
    ax.axhline(0, color="#555", linewidth=0.8, linestyle="--")
    # Annotate divergence points
    b_vals = [df[df["label"]=="bonafide"][f"{prefix}_{i}_mean"].mean() for i in range(n)]
    s_vals = [df[df["label"]=="spoof"][f"{prefix}_{i}_mean"].mean() for i in range(n)]
    diffs = [abs(b-s) for b,s in zip(b_vals, s_vals)]
    max_idx = int(np.argmax(diffs))
    ax.axvline(max_idx, color="#FFD700", linewidth=1, linestyle=":", alpha=0.7)
    ax.text(max_idx + 0.1, ax.get_ylim()[1] * 0.9,
            f"Max diverge\ncoeff {max_idx}", fontsize=7.5, color="#FFD700")

plt.tight_layout()
plt.savefig(f"{OUTPUT}/04_mfcc_vs_lfcc_profiles.png", dpi=150, bbox_inches="tight",
            facecolor="#0f0f0f")
plt.close()
print("✓ Plot 4 done")

# ─────────────────────────────────────────────────────────────────
# PLOT 5 — Violin plots: top 8 features
# ─────────────────────────────────────────────────────────────────
top8 = cd.head(8).index.tolist()
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
fig.patch.set_facecolor("#0f0f0f")
fig.suptitle("Violin Plots — Top 8 Most Discriminative Features\n(quartile lines inside; width = density)",
             fontsize=13, fontweight="bold", color="#fff")

for ax, feat in zip(axes.flat, top8):
    # Clip for viz
    plot_df = df[["label", feat]].copy()
    p1, p99 = np.percentile(plot_df[feat].dropna(), [1, 99])
    plot_df[feat] = plot_df[feat].clip(p1, p99)

    sns.violinplot(data=plot_df, x="label", y=feat,
                   palette=PALETTE, inner="quartile", ax=ax,
                   order=["bonafide", "spoof"])
    d_val = cd[feat]
    ax.set_title(f"{feat.replace('_', ' ')}\nd = {d_val:.3f}", fontsize=9, color="#ddd")
    ax.set_xlabel("", fontsize=8)
    ax.set_ylabel(feat, fontsize=7.5)

plt.tight_layout()
plt.savefig(f"{OUTPUT}/05_violin_top8.png", dpi=150, bbox_inches="tight",
            facecolor="#0f0f0f")
plt.close()
print("✓ Plot 5 done")

# ─────────────────────────────────────────────────────────────────
# PLOT 6 — LFCC individual coefficient Cohen's d heatmap
# ─────────────────────────────────────────────────────────────────
lfcc_d = {f"lfcc_{i}_mean": cd.get(f"lfcc_{i}_mean", 0) for i in range(20)}
mfcc_d = {f"mfcc_{i}_mean": cd.get(f"mfcc_{i}_mean", 0) for i in range(13)}

fig, axes = plt.subplots(2, 1, figsize=(14, 6))
fig.patch.set_facecolor("#0f0f0f")
fig.suptitle("LFCC & MFCC Per-Coefficient Discrimination (Cohen's d)\nHigher = more useful for deepfake detection",
             color="#fff", fontweight="bold", fontsize=12)

for ax, (d_dict, title, color) in zip(axes, [
    (lfcc_d, "LFCC coefficients 0–19 (Linear scale)", "#00BFFF"),
    (mfcc_d, "MFCC coefficients 0–12 (Mel scale)",    "#FF9800"),
]):
    keys = list(d_dict.keys())
    vals = list(d_dict.values())
    bar_colors = ["#F44336" if v >= 0.8 else "#FF9800" if v >= 0.5 else color
                  for v in vals]
    ax.bar(range(len(vals)), vals, color=bar_colors, edgecolor="#0f0f0f", width=0.7)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([k.split("_mean")[0] for k in keys], rotation=45, fontsize=8)
    ax.axhline(0.8, color="#F44336", linestyle="--", linewidth=1, alpha=0.7, label="d=0.8 (large)")
    ax.axhline(0.5, color="#FF9800", linestyle="--", linewidth=1, alpha=0.7, label="d=0.5 (medium)")
    ax.set_title(title, color="#ddd", fontsize=10)
    ax.set_ylabel("Cohen's d", color="#ccc")
    ax.legend(fontsize=8)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=6.5, color="#aaa")

plt.tight_layout()
plt.savefig(f"{OUTPUT}/06_lfcc_mfcc_coeff_discrimination.png", dpi=150, bbox_inches="tight",
            facecolor="#0f0f0f")
plt.close()
print("✓ Plot 6 done")

# ─────────────────────────────────────────────────────────────────
# PLOT 7 — Correlation heatmap of top 15 features (spoof only)
# ─────────────────────────────────────────────────────────────────
top15 = cd.head(15).index.tolist()
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
fig.patch.set_facecolor("#0f0f0f")
fig.suptitle("Feature Correlation Heatmaps — Top 15 Features\n(avoid feeding highly correlated features together into AASIST)",
             color="#fff", fontweight="bold", fontsize=12)

for ax, label in zip(axes, ["spoof", "bonafide"]):
    sub = df[df["label"] == label][top15].dropna()
    corr = sub.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, ax=ax, mask=mask, cmap="RdBu_r", center=0,
                vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 6.5},
                linewidths=0.3, linecolor="#0f0f0f",
                cbar_kws={"shrink": 0.7})
    ax.set_title(f"{label.capitalize()} samples (n={len(sub)})",
                 color="#fff", fontsize=11)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7.5)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=7.5)

plt.tight_layout()
plt.savefig(f"{OUTPUT}/07_correlation_heatmap.png", dpi=150, bbox_inches="tight",
            facecolor="#0f0f0f")
plt.close()
print("✓ Plot 7 done")

# ─────────────────────────────────────────────────────────────────
# PLOT 8 — Branch-level summary: which flowchart branch wins
# ─────────────────────────────────────────────────────────────────
branch_map = {
    "Compression Layer\n(Phase/Codec)": ["group_delay_var", "flatness_std", "flatness_mean",
                                          "rolloff_mean", "bandwidth_mean"],
    "Prosody / Temporal\n(Natural dynamics)": ["zcr_std", "zcr_mean", "jitter", "shimmer",
                                                "f0_std", "f0_mean", "noise_floor", "snr_estimate",
                                                "rms_mean", "rms_std"],
    "Spectral / Cepstral\n(High-freq artifacts)": ["centroid_mean", "centroid_std",
                                                    "flux_mean", "flux_std"] +
                                                   [f"lfcc_{i}_mean" for i in range(20)] +
                                                   [f"mfcc_{i}_mean" for i in range(13)],
}

branch_colors = {
    "Compression Layer\n(Phase/Codec)":          "#CC4444",
    "Prosody / Temporal\n(Natural dynamics)":     "#7B68EE",
    "Spectral / Cepstral\n(High-freq artifacts)": "#2E8B57",
}

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor("#0f0f0f")
fig.suptitle("Branch-Level Feature Analysis\n(matches flowchart — each branch's top contributors)",
             color="#fff", fontweight="bold", fontsize=13)

for ax, (branch, feats) in zip(axes, branch_map.items()):
    existing = [f for f in feats if f in cd.index]
    branch_cd = cd[existing].sort_values(ascending=False).head(10)
    bar_c = [branch_colors[branch] if v < 0.8 else "#F44336" for v in branch_cd.values]
    ax.barh(range(len(branch_cd)), branch_cd.values[::-1].tolist()[::-1],
            color=list(reversed(bar_c)), edgecolor="#0f0f0f", height=0.6)
    ax.set_yticks(range(len(branch_cd)))
    ax.set_yticklabels(branch_cd.index, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0.8, color="#F44336", linestyle="--", linewidth=1, alpha=0.7)
    ax.axvline(0.5, color="#FF9800", linestyle="--", linewidth=1, alpha=0.7)
    avg_d = branch_cd.mean()
    ax.set_title(f"{branch}\nAvg d={avg_d:.3f}  Top={branch_cd.iloc[0]:.3f}",
                 color="#fff", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Cohen's d", color="#ccc")
    for i, v in enumerate(branch_cd.values):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=7.5, color="#ccc")

plt.tight_layout()
plt.savefig(f"{OUTPUT}/08_branch_analysis.png", dpi=150, bbox_inches="tight",
            facecolor="#0f0f0f")
plt.close()
print("✓ Plot 8 done")

# ─────────────────────────────────────────────────────────────────
# PLOT 9 — Final feature selection decision chart
# ─────────────────────────────────────────────────────────────────
# Apply selection rules:
# 1. d >= 0.8 → KEEP (strong)
# 2. d 0.5–0.8 AND from underrepresented branch → KEEP (coverage rule)
# 3. d < 0.5 → DROP (unless only survivor in a branch)

# Assign branch to each feature
feat_branch = {}
for branch, feats in branch_map.items():
    for f in feats:
        feat_branch[f] = branch

selected = []
conditional = []
dropped = []

branch_keep_counts = {b: 0 for b in branch_map}

for feat, d_val in cd.items():
    branch = feat_branch.get(feat, "Unknown")
    if d_val >= 0.8:
        selected.append((feat, d_val, branch, "KEEP — Large effect"))
        branch_keep_counts[branch] = branch_keep_counts.get(branch, 0) + 1
    elif d_val >= 0.5:
        conditional.append((feat, d_val, branch, "KEEP — Medium + coverage"))
        branch_keep_counts[branch] = branch_keep_counts.get(branch, 0) + 1
    else:
        dropped.append((feat, d_val, branch, "DROP — Weak"))

# Ensure minimum 2 per branch — rescue top feature from any dropped branch
for branch in branch_map:
    if branch_keep_counts.get(branch, 0) < 2:
        branch_feats = [(f, d, b, r) for f, d, b, r in dropped if b == branch]
        branch_feats.sort(key=lambda x: -x[1])
        for item in branch_feats[:2]:
            dropped.remove(item)
            selected.append((item[0], item[1], item[2], "KEEP — Coverage rule rescue"))

selection_df = pd.DataFrame(
    selected + conditional + dropped,
    columns=["feature", "cohens_d", "branch", "decision"]
).sort_values("cohens_d", ascending=False)

selection_df.to_csv(f"{OUTPUT}/feature_selection_decisions.csv", index=False)
print("\n=== FEATURE SELECTION SUMMARY ===")
print(selection_df["decision"].value_counts())
print("\nSelected features:", len(selected) + len(conditional))

# Visualise the decision
fig, ax = plt.subplots(figsize=(14, max(8, len(selection_df) * 0.28)))
fig.patch.set_facecolor("#0f0f0f")

decision_colors = {
    "KEEP — Large effect":          "#4CAF50",
    "KEEP — Medium + coverage":     "#FF9800",
    "KEEP — Coverage rule rescue":  "#03A9F4",
    "DROP — Weak":                  "#555",
}
plot_df = selection_df.head(40)  # top 40 for readability
bar_colors = [decision_colors.get(d, "#888") for d in plot_df["decision"]]
ax.barh(range(len(plot_df)), plot_df["cohens_d"].values[::-1].tolist()[::-1],
        color=list(reversed(bar_colors)), edgecolor="#0f0f0f", height=0.7)
ax.set_yticks(range(len(plot_df)))
ax.set_yticklabels(plot_df["feature"], fontsize=8)
ax.invert_yaxis()
ax.axvline(0.8, color="#4CAF50", linestyle="--", linewidth=1.2, alpha=0.8)
ax.axvline(0.5, color="#FF9800", linestyle="--", linewidth=1.2, alpha=0.8)
ax.set_xlabel("Cohen's d", color="#ccc")
ax.set_title("Feature Selection Decisions — AASIST Input Candidates\n(green=strong keep | orange=coverage keep | blue=rescued | grey=drop)",
             color="#fff", fontsize=12, fontweight="bold")

from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=c, label=l) for l, c in decision_colors.items()]
ax.legend(handles=legend_elements, fontsize=8, loc="lower right")

plt.tight_layout()
plt.savefig(f"{OUTPUT}/09_feature_selection_final.png", dpi=150, bbox_inches="tight",
            facecolor="#0f0f0f")
plt.close()
print("✓ Plot 9 done")

# ─────────────────────────────────────────────────────────────────
# STATISTICAL SUMMARY TABLE
# ─────────────────────────────────────────────────────────────────
summary_feats = cd.head(15).index.tolist()
rows = []
for feat in summary_feats:
    b = df[df["label"]=="bonafide"][feat].dropna()
    s = df[df["label"]=="spoof"][feat].dropna()
    t_stat, p_val = stats.ttest_ind(b, s, equal_var=False)
    rows.append({
        "feature":       feat,
        "bonafide_mean": round(b.mean(), 4),
        "bonafide_std":  round(b.std(), 4),
        "spoof_mean":    round(s.mean(), 4),
        "spoof_std":     round(s.std(), 4),
        "cohens_d":      round(cd[feat], 4),
        "p_value":       round(p_val, 6),
        "significant":   "YES" if p_val < 0.05 else "NO",
    })
stats_df = pd.DataFrame(rows)
stats_df.to_csv(f"{OUTPUT}/statistical_summary.csv", index=False)
print("\n=== TOP 15 STATISTICAL SUMMARY ===")
print(stats_df.to_string(index=False))

print("\n\n✅ ALL ANALYSIS COMPLETE")
print(f"Outputs saved to: {OUTPUT}")
print("Files:", os.listdir(OUTPUT))
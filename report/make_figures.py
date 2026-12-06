"""
Figures for report.tex, generated from the executed results in results/.

Run from the repository root:
    python report/make_figures.py

Where a number exists only in a documented run (docs/RESULTS.md,
docs/ACCURACY_INVESTIGATION.md) rather than in a CSV, it is copied verbatim
and the source is named beside it.
"""
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#2F6FD0"
ORANGE = "#E8833A"
GREY = "#9AA3AE"
INK = "#1F2933"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": "#C9CED6",
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#E6E9EE",
    "grid.linewidth": 0.6,
    "xtick.color": INK,
    "ytick.color": INK,
    "legend.frameon": False,
    "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def hbar_labels(ax, bars, fmt="{:.3f}", pad=0.004):
    for bar in bars:
        width = bar.get_width()
        ax.text(width + pad, bar.get_y() + bar.get_height() / 2, fmt.format(width),
                va="center", fontsize=8, color=INK)


# 1. Validation comparison of every model (sequence-balanced MRR) -------------
comp = pd.read_csv(RES / "comparison" / "all_models_validation_sequence_metrics.csv")
names = {
    "B1_Majority": "B1 Majority",
    "B2_UnigramPrior": "B2 Unigram prior",
    "B3_Markov1_k0.001": "B3 Markov-1",
    "B4_Markov2_m5": "B4 Markov-2",
    "B5_PrefixSpan_sup0.01_conf0.7": "B5 PrefixSpan rules",
    "B6_NegativeRules": "B6 Negative rules",
    "LightGBM_Grid_config9": "LightGBM (grid)*",
    "LightGBM_Optuna": "LightGBM (Optuna)",
    "LightGBM_HalvingRandomSearchCV": "LightGBM (halving)",
    "XGBoost_Optuna": "XGBoost (Optuna)",
}
comp["label"] = comp["model"].map(names)
comp = comp.sort_values("seq_mrr")
fig, ax = plt.subplots(figsize=(6.2, 3.4))
colors = [BLUE if ("LightGBM" in m or "XGBoost" in m) else GREY for m in comp["model"]]
bars = ax.barh(comp["label"], comp["seq_mrr"], color=colors, height=0.6)
hbar_labels(ax, bars)
ax.set_xlabel("Sequence-balanced MRR (validation split)")
ax.set_xlim(0, 0.62)
ax.grid(axis="y", visible=False)
save(fig, "model_comparison")

# 2. Top-1 against top-5 for the main families --------------------------------
keep = ["B1_Majority", "B3_Markov1_k0.001", "B4_Markov2_m5",
        "B5_PrefixSpan_sup0.01_conf0.7", "XGBoost_Optuna", "LightGBM_Optuna"]
sub = comp.set_index("model").loc[keep]
fig, ax = plt.subplots(figsize=(6.2, 2.8))
x = range(len(sub))
ax.bar([i - 0.19 for i in x], sub["seq_top_1"], width=0.36, color=GREY, label="top-1")
ax.bar([i + 0.19 for i in x], sub["seq_top_5"], width=0.36, color=BLUE, label="top-5")
ax.set_xticks(list(x))
ax.set_xticklabels([names[m].replace(" (Optuna)", "") for m in keep], fontsize=8)
ax.set_ylabel("Accuracy (validation)")
ax.set_ylim(0, 0.9)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", ncol=2)
save(fig, "topk_comparison")

# 3. Effect of prefix masking (docs/RESULTS.md section 10.1) -------------------
mask = pd.DataFrame({
    "model": ["B1 Majority", "B2 Unigram", "B3 Markov-1", "B4 Markov-2", "B5 PrefixSpan", "XGBoost"],
    "before": [0.2497, 0.1174, 0.3518, 0.4312, 0.4311, 0.5025],
    "after": [0.3254, 0.1252, 0.3935, 0.4583, 0.4588, 0.5033],
})
fig, ax = plt.subplots(figsize=(6.2, 2.7))
x = range(len(mask))
ax.bar([i - 0.19 for i in x], mask["before"], width=0.36, color=GREY, label="before masking")
ax.bar([i + 0.19 for i in x], mask["after"], width=0.36, color=BLUE, label="after masking")
ax.set_xticks(list(x))
ax.set_xticklabels(mask["model"], fontsize=8)
ax.set_ylabel("Sequence MRR (validation)")
ax.set_ylim(0, 0.6)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", ncol=2)
save(fig, "masking_effect")

# 4. XGBoost stopping criteria disagree (docs/XGBOOST_SEARCH_GUIDE.md) ---------
rounds = [115, 134, 196, 400]
logloss = [2.2733, 2.2781, 2.2556, 2.2699]
mrr = [0.4736, 0.4741, 0.4856, 0.4923]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.2, 2.4))
a1.plot(rounds, logloss, color=ORANGE, lw=2, marker="o", ms=5)
a1.set_title("Multiclass log loss (lower is better)", fontsize=9)
a1.set_xlabel("Boosting rounds")
a2.plot(rounds, mrr, color=BLUE, lw=2, marker="o", ms=5)
a2.set_title("Sequence MRR (higher is better)", fontsize=9)
a2.set_xlabel("Boosting rounds")
a1.annotate("old stop: 115", (115, 2.2733), xytext=(170, 2.276), fontsize=7,
            arrowprops=dict(arrowstyle="->", color=INK, lw=0.6))
fig.tight_layout()
save(fig, "xgboost_stopping")

# 5. Lookup ceiling against LightGBM ------------------------------------------
look = pd.read_csv(RES / "diagnostics" / "lookup_ceiling.csv")
ctx = {"last1": "last 1", "last2": "last 2", "last3": "last 3",
       "full_ordered_prefix": "full prefix", "prefix_as_set": "prefix as set"}
fig, ax = plt.subplots(figsize=(6.2, 2.7))
ax.bar(look["context"].map(ctx), look["loo_mrr"], color=GREY, width=0.55,
       label="best lookup (leave-one-out)")
ax.axhline(0.5534, color=BLUE, lw=2, label="LightGBM, same fold (0.553)")
for i, v in enumerate(look["loo_mrr"]):
    ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
ax.set_ylabel("Sequence MRR")
ax.set_ylim(0, 0.65)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right")
save(fig, "lookup_ceiling")

# 6. Fixed-weight blend sweep --------------------------------------------------
blend = pd.read_csv(RES / "diagnostics" / "blend_sweep.csv").sort_values("lightgbm_weight")
fig, ax = plt.subplots(figsize=(6.2, 2.5))
ax.plot(blend["lightgbm_weight"], blend["seq_mrr"], color=BLUE, lw=2, marker="o", ms=5)
ax.set_xlabel("Weight on LightGBM (1 - weight on Markov-2)")
ax.set_ylabel("Sequence MRR (fold 0)")
save(fig, "blend_sweep")

# 7. Tactic abstraction, hierarchical lambda ----------------------------------
tac = pd.read_csv(RES / "tactics" / "tactic_cv_summary.csv")
hier = tac[tac["model"].str.startswith("B_hierarchical")].copy()
hier["lam"] = hier["model"].str.extract(r"lambda([\d.]+)").astype(float)
hier = hier.sort_values("lam")
prefix_a = tac.loc[tac["model"].str.startswith("A_"), "seq_mrr"].item()
fig, ax = plt.subplots(figsize=(6.2, 2.5))
ax.plot(hier["lam"], hier["seq_mrr"], color=BLUE, lw=2, marker="o", ms=5,
        label="design B: output reweighting")
ax.axhline(prefix_a, color=ORANGE, lw=2, ls="--", label=f"design A: tactic features ({prefix_a:.4f})")
ax.set_xlabel(r"Tactic weight $\lambda$")
ax.set_ylabel("Sequence MRR (5-fold)")
ax.legend(loc="lower left")
save(fig, "tactic_lambda")

# 8. Dataset difficulty: conditional entropy ----------------------------------
ds = pd.read_csv(RES / "comparison" / "dataset_structural_comparison.csv", index_col=0)
cols = list(ds.columns)
short = ["Sightings v2", "CPTC stage", "CPTC stage|service"]
ent = ds.loc[[i for i in ds.index if "cond_entropy" in i]]
fig, ax = plt.subplots(figsize=(6.2, 2.6))
x = range(len(cols))
for j, (row, color) in enumerate(zip(ent.index, [GREY, BLUE])):
    label = "last-1 context" if row.startswith("last1") else "last-2 context"
    ax.bar([i + (j - 0.5) * 0.36 for i in x], ent.loc[row], width=0.36, color=color, label=label)
ax.set_xticks(list(x))
ax.set_xticklabels(short)
ax.set_ylabel("Conditional entropy (bits)")
ax.grid(axis="x", visible=False)
ax.legend()
save(fig, "dataset_entropy")

# 9. Calibration (artifacts/model_card.json) ----------------------------------
import json
cal = json.loads((ROOT / "artifacts" / "calibration.json").read_text())
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.2, 2.4), gridspec_kw={"width_ratios": [1, 1.4]})
a1.bar(["before", "after"], [cal["ece_before"], cal["ece_after"]], color=[GREY, BLUE], width=0.5)
a1.set_title("Expected calibration error", fontsize=9)
for i, v in enumerate([cal["ece_before"], cal["ece_after"]]):
    a1.text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=8)
a1.grid(axis="x", visible=False)
labels = ["stated (before)", "stated (after)", "observed"]
vals = [cal["mean_confidence_before"], cal["mean_confidence_after"], cal["observed_accuracy"]]
a2.bar(labels, vals, color=[GREY, BLUE, INK], width=0.5)
for i, v in enumerate(vals):
    a2.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
a2.set_title("Mean top-1 confidence vs accuracy", fontsize=9)
a2.set_ylim(0, 0.6)
a2.grid(axis="x", visible=False)
fig.tight_layout()
save(fig, "calibration")

# 10. CPTC model ordering -----------------------------------------------------
cp = pd.read_csv(RES / "cptc" / "cptc_summary.csv")
order = ["B1_Majority", "B3_Markov1", "B4_Markov2", "LightGBM_softprob"]
lab = ["Majority", "Markov-1", "Markov-2", "LightGBM"]
fig, ax = plt.subplots(figsize=(6.2, 2.6))
x = range(len(order))
for j, (d, color) in enumerate(zip(["stage only", "stage|service"], [GREY, BLUE])):
    vals = cp[cp["dataset"] == d].set_index("model").loc[order, "seq_mrr"]
    ax.bar([i + (j - 0.5) * 0.36 for i in x], vals, width=0.36, color=color, label=d)
ax.set_xticks(list(x))
ax.set_xticklabels(lab)
ax.set_ylabel("Sequence MRR (5-fold)")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left")
save(fig, "cptc_models")

# 11. Resolving power of evaluation designs -----------------------------------
rp = pd.read_csv(RES / "diagnostics" / "resolving_power.csv")
fig, ax = plt.subplots(figsize=(6.2, 2.3))
lbl = ["single holdout (545)", "test split (543)", "5-fold CV (2,178)"]
bars = ax.barh(lbl, rp["min_unpaired_detectable_diff"], color=[GREY, GREY, BLUE], height=0.5)
hbar_labels(ax, bars, "{:.4f}", pad=0.0004)
ax.axvline(0.0047, color=ORANGE, lw=2, ls="--")
ax.text(0.0052, 2.35, "spread of 3 LightGBM searches = 0.0047", fontsize=7, color=ORANGE)
ax.set_xlabel("Smallest detectable MRR difference (unpaired, 95%)")
ax.set_xlim(0, 0.045)
ax.grid(axis="y", visible=False)
save(fig, "resolving_power")

# 13. Held-out test against cross-validation (DEC-26) -------------------------
tv = pd.read_csv(RES / "test" / "test_vs_cv.csv")
order = ["B1_Majority", "B3_Markov1", "B5_PrefixSpan", "B4_Markov2", "LightGBM_served"]
lab = ["B1 Majority", "B3 Markov-1", "B5 PrefixSpan", "B4 Markov-2", "LightGBM (served)"]
tv = tv.set_index("model").loc[order]
fig, ax = plt.subplots(figsize=(6.2, 2.9))
y = list(range(len(order)))
ax.barh([i + 0.19 for i in y], tv["cv_seq_mrr"], height=0.36, color=GREY,
        label="5-fold CV (development, 2,178 seq.)")
bars = ax.barh([i - 0.19 for i in y], tv["test_seq_mrr"], height=0.36, color=BLUE,
               label="held-out test (543 seq.), 95% CI",
               xerr=[tv["test_seq_mrr"] - tv["test_mrr_ci_low"],
                     tv["test_mrr_ci_high"] - tv["test_seq_mrr"]],
               error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 2})
for bar, high in zip(bars, tv["test_mrr_ci_high"]):
    ax.text(high + 0.006, bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.3f}", va="center", fontsize=8, color=INK)
ax.set_yticks(y)
ax.set_yticklabels(lab)
ax.set_xlabel("Sequence-balanced MRR")
ax.set_xlim(0, 0.66)
ax.grid(axis="y", visible=False)
ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=7.5)
save(fig, "test_vs_cv")

# 14. Lead over Markov-2 by prefix length on the test split --------------------
bl = pd.read_csv(RES / "test" / "test_by_prefix_len.csv")
buckets = ["2", "3", "4", "5", "6+"]
fig, ax = plt.subplots(figsize=(6.2, 2.6))
for model, color, name, offset in [("B4_Markov2", GREY, "B4 Markov-2", -0.026),
                                   ("LightGBM_served", BLUE, "LightGBM (served)", 0.012)]:
    vals = bl[bl["model"] == model].set_index("bucket").loc[buckets, "mrr"]
    ax.plot(buckets, vals, marker="o", color=color, lw=2, label=name)
    for b, v in zip(buckets, vals):
        ax.text(b, v + offset, f"{v:.3f}", ha="center", fontsize=7, color=color)
ax.set_xlabel("Techniques already observed (prefix length)")
ax.set_ylabel("MRR on test (example-level)")
ax.set_ylim(0.4, 0.68)
ax.legend(loc="upper left")
save(fig, "test_by_prefix_len")

# 12. EDA figures produced by src/eda (copied unchanged) ----------------------
for name in ["01_length_class_share", "02_length_hist_ge4", "03_top20_techniques",
             "04_zipf_rank_freq", "05_monthly_volume", "07_top10_repeated_seqs",
             "08_first_last_techniques", "09_cooccurrence_lift", "10_transition_heatmaps",
             "11_next_label_dist", "13_diversity_ratio", "14_order_signal_test",
             "15_order_control_test", "16_fpgrowth_vs_apriori_runtime"]:
    shutil.copy(RES / "eda" / "figures" / f"{name}.png", OUT / f"eda_{name}.png")

print("figures written to", OUT)

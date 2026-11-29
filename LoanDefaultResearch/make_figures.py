"""
make_figures.py -- draws the figures used in the paper from YOUR result files.

No image is taken from anywhere else: every figure is drawn from CSV files that Notebook 04 writes.

  Paper Fig. 2   Paper_Fig2_threshold_study     <- results/threshold_study_results.csv      (Notebook 04, Section A)
  Paper Fig. 3   Paper_Fig3_feature_variants    <- results/confidence_intervals.csv         (Notebook 04, CI cell)
  Paper Fig. 4   Paper_Fig4_placebo             <- results/confidence_intervals.csv
                                                   results/random_donor_null_summary.csv    (Notebook 04, Section E)
  (not in the paper) Extra_test_PRAUC_by_strategy <- results/final_test_results.csv         (Notebook 04, test cell)
  Paper Fig. 1 (class distribution) is NOT made here: it is your own figures/fig1.png.

HOW TO RUN (Jupyter Notebook)
  1. Put this file in the project root, i.e. the folder that contains datasets/, notebooks/ and results/.
  2. Open any notebook and run one cell:
         %run ../make_figures.py          (if the notebook is inside notebooks/)
         %run make_figures.py             (if the notebook is in the project root)
     Or copy the whole file into a notebook cell and run it.
  3. The figures are written to  results/figures/Paper_Figures/  as .png and .pdf.
     Use the PDF files in LaTeX (sharp text).

Design choices (why the old charts looked flat):
  * Old charts drew PR-AUC bars on a 0-1 axis, so 0.01 differences were ~1% of the axis.
  * Every panel gets its OWN zoomed x-range but the SAME span in every panel, so the visual
    size of a difference is comparable across models.
  * Dots (not bars) are used because a truncated axis is only misleading for bars.
  * Every dot is labelled with its value; bars are Nadeau-Bengio corrected 95% intervals.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

def find_project_root():
    """Folder that contains results/: the script's own folder, else the working folder, else its parent."""
    candidates = []
    try:
        candidates.append(Path(__file__).resolve().parent)      # works with %run and python make_figures.py
    except NameError:
        pass                                                    # pasted into a notebook cell
    candidates += [Path.cwd(), Path.cwd().parent]
    for folder in candidates:
        if (folder / "results").is_dir():
            return folder
    raise SystemExit("Could not find the results/ folder. Put make_figures.py in the project root "
                     "(the folder that contains datasets/, notebooks/ and results/).")


ROOT = find_project_root()
RES = ROOT / "results"
OUT = RES / "figures" / "Paper_Figures"
OUT.mkdir(parents=True, exist_ok=True)


def read_result(name, produced_by):
    path = RES / name
    if not path.exists():
        raise SystemExit(f"Missing {path}\nIt is written by {produced_by}. Run that part of Notebook 04 first.")
    return pd.read_csv(path)


print("Project root:", ROOT)

# IEEE single-column width is 3.5 in. Fonts >= 7 pt after scaling.
plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42,
})

MODELS = ["Logistic Regression", "Random Forest", "XGBoost"]
# Okabe-Ito colour-blind-safe palette + distinct marker shapes (readable in greyscale too)
STRAT = {
    "Baseline":              ("Baseline", "#000000", "o"),
    "SMOTENC":               ("SMOTENC", "#0072B2", "s"),
    "Random_Over_Sampling":  ("Random over-sampling", "#009E73", "^"),
    "Random_Under_Sampling": ("Random under-sampling", "#D55E00", "D"),
}
VARIANT = {
    "Original":             ("Original", "#000000", "o"),
    "Fused":                ("Fused", "#0072B2", "s"),
    "Fused_No_Eligibility": ("Fused-NoFlag", "#E69F00", "^"),
}
SPAN = 0.045  # identical x-span in every panel


def panel_limits(values, span=SPAN):
    centre = (min(values) + max(values)) / 2
    # shift window slightly right so right-hand value labels never get clipped
    return centre - span * 0.45, centre + span * 0.55


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / f"{name}.png")


# ---------------------------------------------------------------- Fig. 2
def fig2_test_prauc():
    t = read_result("final_test_results.csv", "the final test evaluation cell")
    t = t[t.Dataset == "Original"]
    fig, axes = plt.subplots(3, 1, figsize=(3.5, 3.6))
    for ax, model in zip(axes, MODELS):
        g = t[t.Model == model].set_index("Strategy")
        order = list(STRAT)
        vals = [g.loc[s, "PR_AUC"] for s in order]
        lo, hi = panel_limits(vals)
        for i, s in enumerate(order):
            label, col, mk = STRAT[s]
            v = g.loc[s, "PR_AUC"]
            ax.plot(v, i, mk, color=col, ms=6)
            ax.annotate(f"{v:.4f}", (v, i), xytext=(6, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=6.5)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([STRAT[s][0] for s in order])
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_xlim(lo, hi)
        ax.set_title(model, loc="left", fontweight="bold")
        ax.grid(axis="x", lw=0.3, alpha=0.6)
    axes[-1].set_xlabel("Held-out test PR-AUC (each panel zoomed to the same 0.045-wide window)")
    fig.tight_layout(h_pad=0.8)
    save(fig, "Extra_test_PRAUC_by_strategy")


# ---------------------------------------------------------------- Fig. 3
def fig3_variants():
    ci = read_result("confidence_intervals.csv", "the confidence-interval cell")
    ci = ci[(ci.Metric == "PR_AUC") & (ci.Strategy == "Baseline")]
    fig, axes = plt.subplots(3, 1, figsize=(3.5, 2.9))
    for ax, model in zip(axes, MODELS):
        g = ci[ci.Model == model].set_index("Dataset")
        order = list(VARIANT)
        means = [g.loc[d, "Mean"] for d in order]
        lo, hi = panel_limits(means, span=0.05)
        for i, d in enumerate(order):
            label, col, mk = VARIANT[d]
            r = g.loc[d]
            ax.errorbar(r.Mean, i, xerr=[[r.Mean - r.CI_Lower], [r.CI_Upper - r.Mean]],
                        fmt=mk, color=col, ms=5, capsize=2, lw=1)
            ax.annotate(f"{r.Mean:.4f}", (r.CI_Upper, i), xytext=(4, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=6.5)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([VARIANT[d][0] for d in order])
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_xlim(lo, hi)
        ax.set_title(model, loc="left", fontweight="bold")
        ax.grid(axis="x", lw=0.3, alpha=0.6)
    axes[-1].set_xlabel("Baseline repeated-CV PR-AUC, mean with corrected 95% CI")
    fig.tight_layout(h_pad=0.8)
    save(fig, "Paper_Fig3_feature_variants")


# ---------------------------------------------------------------- Fig. 4
def fig4_placebo():
    """Original vs matched donors (corrected 95% CI) vs the 20 random-donor draws (mean, min-max range)."""
    ci = read_result("confidence_intervals.csv", "the confidence-interval cell")
    ci = ci[(ci.Metric == "PR_AUC") & (ci.Strategy == "Baseline")]
    null = read_result("random_donor_null_summary.csv", "Section E, Step 3").set_index("Model")
    fig, axes = plt.subplots(3, 1, figsize=(3.5, 2.9))
    for ax, model in zip(axes, MODELS):
        g = ci[ci.Model == model].set_index("Dataset")
        rows = {
            "Original features": (g.loc["Original", "Mean"], g.loc["Original", "CI_Lower"], g.loc["Original", "CI_Upper"], "#000000", "o"),
            "Matched donors": (g.loc["Fused", "Mean"], g.loc["Fused", "CI_Lower"], g.loc["Fused", "CI_Upper"], "#0072B2", "s"),
            "Random donors (20 draws)": (null.loc[model, "Random_Mean"], null.loc[model, "Random_Min"], null.loc[model, "Random_Max"], "#D55E00", "D"),
        }
        means = [v[0] for v in rows.values()]
        lo, hi = panel_limits(means, span=0.05)
        for i, (label, (m, l, u, col, mk)) in enumerate(rows.items()):
            ax.errorbar(m, i, xerr=[[m - l], [u - m]], fmt=mk, color=col, ms=5, capsize=2, lw=1)
            ax.annotate(f"{m:.4f}", (u, i), xytext=(4, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=6.5)
        ax.set_yticks(range(3))
        ax.set_yticklabels(list(rows))
        ax.set_ylim(2.5, -0.5)
        ax.set_xlim(lo, hi)
        n_draws = int(null.loc[model, "Number_of_Draws"])
        # empirical p = (1 + #draws at least as good as matched) / (1 + n_draws)
        n_as_good = int(round(null.loc[model, "Empirical_P_Value"] * (n_draws + 1))) - 1
        ax.set_title(f"{model}   (matched above {n_draws - n_as_good} of {n_draws} random draws)",
                     loc="left", fontweight="bold", fontsize=7.5)
        ax.grid(axis="x", lw=0.3, alpha=0.6)
    axes[-1].set_xlabel("Baseline CV PR-AUC (bars: corrected 95% CI; random donors: min-max of draws)")
    fig.tight_layout(h_pad=0.8)
    save(fig, "Paper_Fig4_placebo")


# ---------------------------------------------------------------- Fig. 5
def fig5_threshold_study():
    th = read_result("threshold_study_results.csv", "Section A, Step 2")
    th = th[th.Dataset == "Original"]
    fig, axes = plt.subplots(3, 1, figsize=(3.5, 3.6))
    for ax, model in zip(axes, MODELS):
        g = th[th.Model == model]
        order = list(STRAT)
        d = g[g.Threshold_Rule == "fixed_0.5"].set_index("Strategy")
        t = g[g.Threshold_Rule == "OOF_optimal"].set_index("Strategy")
        vals = [d.loc[s, "F1"] for s in order] + [t.loc[s, "F1"] for s in order]
        lo, hi = panel_limits(vals, span=0.07)
        for i, s_ in enumerate(order):
            ax.plot([d.loc[s_, "F1"], t.loc[s_, "F1"]], [i, i], color="0.7", lw=1.2, zorder=1)
            ax.plot(d.loc[s_, "F1"], i, "o", mfc="white", mec="0.35", ms=5.5, zorder=2)
            ax.plot(t.loc[s_, "F1"], i, "o", color="black", ms=5.5, zorder=3)
            ax.annotate(f"{t.loc[s_, 'F1']:.3f}  (t*={t.loc[s_, 'Threshold']:.2f})", (max(d.loc[s_, "F1"], t.loc[s_, "F1"]), i),
                        xytext=(6, 0), textcoords="offset points", ha="left", va="center", fontsize=6.3)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([STRAT[s_][0] for s_ in order])
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_xlim(lo, hi)
        ax.set_title(model, loc="left", fontweight="bold")
        ax.grid(axis="x", lw=0.3, alpha=0.6)
    axes[-1].set_xlabel("Held-out test F1 (Original features)")
    fig.tight_layout(h_pad=0.8, rect=[0, 0, 1, 0.95])
    h1, = axes[0].plot([], [], "o", mfc="white", mec="0.35", ls="none", label="default threshold 0.5")
    h2, = axes[0].plot([], [], "o", color="black", ls="none", label="tuned threshold t*")
    fig.legend(handles=[h1, h2], loc="upper center", ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.0))
    save(fig, "Paper_Fig2_threshold_study")


if __name__ == "__main__":
    fig5_threshold_study()   # paper Fig. 2
    fig3_variants()          # paper Fig. 3
    fig4_placebo()           # paper Fig. 4
    fig2_test_prauc()        # extra (not used in the paper)
    print("\nDone. Figures are in:", OUT)

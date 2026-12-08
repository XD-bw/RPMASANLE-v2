"""Render Fig. 2 from the aggregate CSV tables distributed with the repository."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "figure_source_data"
OUT_DIR = ROOT / "outputs" / "fig2_demo"
OUT_DIR.mkdir(parents=True, exist_ok=True)



COLORS = {
    "baseline": "#9AA5B1",
    "residual_only": "#788C9E",
    "LMMD_only": "#2958DB",
    "RPMASANLE": "#C71919",
    "cnn": "#EE7D0F",
    "mlp": "#5B6672",
}

ORDER = ["baseline", "residual_only", "LMMD_only", "RPMASANLE"]
LABELS = ["Baseline", "Residual only", "LMMD only", "RPMASANLE"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 6,
    "axes.labelsize": 6.2,
    "xtick.labelsize": 5.7,
    "ytick.labelsize": 5.7,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "hatch.linewidth": 0.45,
})

fig = plt.figure(
    figsize=(180 / 25.4, 127 / 25.4),
    facecolor="white",
)

positions = {
    "a": [0.078, 0.570, 0.526, 0.292],
    "b": [0.683, 0.570, 0.300, 0.292],
    "c": [0.078, 0.137, 0.222, 0.275],
    "d": [0.382, 0.137, 0.222, 0.275],
    "e": [0.683, 0.137, 0.300, 0.275],
}

axes = {key: fig.add_axes(value) for key, value in positions.items()}


def header(key, title, subtitle=None):
    box = axes[key].get_position()
    y = box.y1 + 0.061

    fig.text(
        box.x0 - 0.033, y, key,
        fontsize=8, fontweight="bold", va="baseline",
    )
    fig.text(
        box.x0, y, title,
        fontsize=6.7, va="baseline",
    )

    if subtitle:
        fig.text(
            box.x0, y - 0.026, subtitle,
            fontsize=5.3, color="#555555", va="baseline",
        )


def errors():
    return {
        "elinewidth": 0.65,
        "capsize": 1.5,
        "capthick": 0.65,
        "ecolor": "#252525",
    }



a = axes["a"]
raw = pd.read_csv(DATA / "Fig2a_target_PRf1_per_config_seed_host.csv")
macro = raw.groupby(["config", "trial"]).f1.mean().reset_index()

w = 0.19

for i, cfg in enumerate(ORDER):
    groups = [
        raw[(raw.config == cfg) & (raw.host == host)].f1.to_numpy()
        for host in ["Human", "Swine", "Avian"]
    ]
    means = [values.mean() for values in groups]
    sd = [values.std(ddof=0) for values in groups]

    a.bar(
        np.arange(3) + (i - 1.5) * w,
        means,
        width=w,
        yerr=sd,
        color=COLORS[cfg],
        error_kw=errors(),
        zorder=2,
    )

    values = macro[macro.config == cfg].f1.to_numpy()

    a.errorbar(
        3 + (i - 1.5) * w,
        values.mean(),
        yerr=values.std(ddof=0),
        fmt="D",
        ms=3.2,
        mfc=COLORS[cfg],
        mec="#222222",
        mew=0.45,
        color=COLORS[cfg],
        zorder=3,
        **errors(),
    )

a.set(
    xlim=(-0.62, 3.55),
    ylim=(0.70, 1.03),
    yticks=[0.7, 0.8, 0.9, 1.0],
    xticks=[0, 1, 2, 3],
    xticklabels=["Human", "Swine", "Avian", "Macro"],
    ylabel="Target-domain F1 score",
)

header("a", "Ablation analysis")
box = a.get_position()

fig.legend(
    [Patch(facecolor=COLORS[cfg]) for cfg in ORDER],
    LABELS,
    loc="upper left",
    bbox_to_anchor=(box.x0, box.y1 + 0.033),
    bbox_transform=fig.transFigure,
    ncol=4,
    fontsize=5.35,
    borderaxespad=0,
    handlelength=1.15,
    handletextpad=0.35,
    columnspacing=0.85,
)



b = axes["b"]
gap = pd.read_csv(ROOT / "results" / "baselines" / "gap" / "gap_results.csv")

for cfg, marker in [("baseline", "s"), ("RPMASANLE", "o")]:
    grouped = gap[gap.model == cfg].groupby("gap").macro_F1
    mean = grouped.mean()
    sd = grouped.apply(lambda values: np.std(values, ddof=0))

    b.errorbar(
        mean.index,
        mean.to_numpy(),
        yerr=sd.to_numpy(),
        color=COLORS[cfg],
        fmt=marker + "-",
        lw=1,
        ms=3,
        capsize=1.5,
        elinewidth=0.7,
        capthick=0.7,
        label="Baseline" if cfg == "baseline" else cfg,
    )

b.set(
    xlim=(0.65, 7.35),
    ylim=(0.74, 1),
    xticks=np.arange(1, 8),
    yticks=[0.75, 0.8, 0.85, 0.9, 0.95, 1],
    xlabel="Temporal gap (years)",
    ylabel="Target-domain macro-F1",
)

b.legend(
    loc="lower left",
    fontsize=5.5,
    handlelength=1.6,
    borderaxespad=0.25,
    labelspacing=0.35,
)

header(
    "b",
    "Temporal-gap evaluation",
    "Train: 2009 to (2022 - gap); test: 2022-2026",
)



c = axes["c"]

mlp_trials = pd.read_csv(DATA / "Fig2c_classifier_ladder_mlp_per_trial.csv")
mlp_f1 = mlp_trials.loc[mlp_trials["Config Key"] == "mlp_plain", "F1 Score"]
cnn_trials = pd.read_csv(DATA / "Fig2c_classifier_ladder_cnn_per_seed.csv")
cnn_f1 = cnn_trials.loc[cnn_trials["config"] == "cnn", "macro_f1"]

baseline_macro = macro[macro.config == "baseline"].f1
full_macro = macro[macro.config == "RPMASANLE"].f1

lad = [
    (
        "MLP\n(ESM-2)",
        mlp_f1.mean(),
        mlp_f1.std(ddof=0),
        COLORS["mlp"],
    ),
    (
        "MHA\nbaseline",
        baseline_macro.mean(),
        baseline_macro.std(ddof=0),
        COLORS["baseline"],
    ),
    (
        "One-hot\nCNN",
        cnn_f1.mean(),
        cnn_f1.std(ddof=0),
        COLORS["cnn"],
    ),
    (
        "RPMASANLE",
        full_macro.mean(),
        full_macro.std(ddof=0),
        COLORS["RPMASANLE"],
    ),
]

for i, (name, mean, sd, color) in enumerate(lad):
    c.bar(
        i,
        mean,
        width=0.58,
        yerr=sd,
        color=color,
        error_kw=errors(),
    )
    c.text(
        i, mean + sd + 0.006, f"{mean:.3f}",
        ha="center", fontsize=5.5,
    )

c.set(
    ylim=(0.78, 1.035),
    xlim=(-0.5, 3.5),
    yticks=[0.8, 0.85, 0.9, 0.95, 1],
    xticks=np.arange(4),
    xticklabels=[item[0] for item in lad],
    ylabel="Target-domain macro-F1",
)

c.tick_params(axis="x", labelsize=5.0)
header("c", "Classifier comparison")



d = axes["d"]
tier_trials = pd.read_csv(DATA / "Fig2d_similarity_tiers_per_seed.csv")
band_order = ["high", "medium", "low"]
vals = {}
for model, trials in tier_trials.groupby("config"):
    by_band = trials.groupby("band")["macro_f1"]
    vals[model] = {
        "mean": by_band.mean().loc[band_order].to_numpy(),
        "sd": by_band.std(ddof=0).loc[band_order].to_numpy(),
    }
x = np.arange(3)
w = 0.32

for cfg, offset in [("cnn", -w / 2), ("RPMASANLE", w / 2)]:
    d.bar(
        x + offset,
        vals[cfg]["mean"],
        width=w,
        yerr=vals[cfg]["sd"],
        color=COLORS[cfg],
        error_kw=errors(),
        label="One-hot CNN" if cfg == "cnn" else cfg,
        zorder=2,
    )

for i in range(3):
    upper = max(
        vals["cnn"]["mean"][i] + vals["cnn"]["sd"][i],
        vals["RPMASANLE"]["mean"][i] + vals["RPMASANLE"]["sd"][i],
    )
    gain = 100 * (
        vals["RPMASANLE"]["mean"][i] - vals["cnn"]["mean"][i]
    )

    d.text(
        i, upper + 0.018, f"{gain:+.2f} pp",
        ha="center", fontsize=5.5, color="#333333",
    )

band_counts = tier_trials.groupby("band")["n"].first()
d.set(
    ylim=(0.60, 1.08),
    xlim=(-0.55, 2.55),
    yticks=[0.6, 0.7, 0.8, 0.9, 1],
    xticks=x,
    xticklabels=[
        f"{label}\n(n = {band_counts[band]:,})"
        for band, label in zip(band_order, ["0.90-1.00", "0.80-<0.90", "<0.80"])
    ],
    ylabel="Target-domain macro-F1",
    xlabel="Nearest-source\n3-mer similarity",
)

d.tick_params(axis="x", labelsize=5.1)
header("d", "Sequence-similarity analysis")
box = d.get_position()

fig.legend(
    [
        Patch(facecolor=COLORS["cnn"]),
        Patch(facecolor=COLORS["RPMASANLE"]),
    ],
    ["One-hot CNN", "RPMASANLE"],
    fontsize=5.25,
    ncol=2,
    loc="upper left",
    bbox_to_anchor=(box.x0, box.y1 + 0.030),
    bbox_transform=fig.transFigure,
    borderaxespad=0,
    handlelength=1.1,
    handletextpad=0.35,
    columnspacing=0.7,
)



e = axes["e"]
ari = pd.read_csv(DATA / "Fig2e_ari_same_checkpoints.csv")
ari = ari[ari.domain == "target"]

x = np.arange(4)
w = 0.38
layers = ["f_attn", "f2_bottleneck"]

for i, cfg in enumerate(ORDER):
    layer_values = [
        ari[(ari.config == cfg) & (ari.layer == layer)].ARI.to_numpy()
        for layer in layers
    ]
    label_tops = [
        values.mean() + values.std(ddof=0)
        for values in layer_values
    ]

    for j, layer in enumerate(layers):
        values = layer_values[j]
        assert len(values) == 5, (
            f"{cfg} / {layer}: expected 5 runs, found {len(values)}"
        )

        mean = values.mean()
        sd = values.std(ddof=0)
        pos = i + (j - 0.5) * w

        e.bar(
            pos,
            mean,
            width=w,
            yerr=sd,
            color=COLORS[cfg],
            hatch="///" if j == 0 else None,
            edgecolor="white" if j == 0 else COLORS[cfg],
            linewidth=0.5,
            error_kw=errors(),
            zorder=2,
        )

        label_y = mean + sd + 0.014

        if j == 1 and abs(label_tops[0] - label_tops[1]) < 0.06:
            label_y += 0.07

        e.text(
            pos, label_y, f"{mean:.3f}",
            fontsize=5.15, ha="center", color="#333333",
        )

e.set(
    ylim=(0, 1.075),
    xlim=(-0.6, 3.6),
    yticks=[0, 0.25, 0.5, 0.75, 1],
    xticks=x,
    xticklabels=[
        "Baseline",
        "Residual\nonly",
        "LMMD\nonly",
        "RPMASANLE",
    ],
    ylabel="Adjusted Rand index (ARI)",
)

e.tick_params(axis="x", labelsize=5.4)

header(
    "e",
    "Host-label clustering (k-means, k = 3)",
    "Same checkpoints as a; five model trials",
)

box = e.get_position()

fig.legend(
    [
        Patch(
            facecolor="#9AA5B1",
            edgecolor="white",
            hatch="///",
        ),
        Patch(facecolor="#9AA5B1"),
    ],
    ["Attention features", "Bottleneck features"],
    fontsize=5.3,
    ncol=2,
    loc="upper left",
    bbox_to_anchor=(box.x0, box.y1 + 0.020),
    bbox_transform=fig.transFigure,
    borderaxespad=0,
    handlelength=1.5,
    handletextpad=0.35,
    columnspacing=0.85,
)

fig.text(
    0.078,
    0.020,
    "Mean \u00b1 population SD (five model trials); "
    "diamonds: macro-F1; pp: percentage points.",
    fontsize=5.3,
    color="#444444",
)



for ax in axes.values():
    ax.xaxis.label.set_linespacing(1.4)
    for tick in ax.get_xticklabels():
        tick.set_linespacing(1.4)

fig.canvas.draw()

for ext, kwargs in [
    ("png", {"dpi": 600}),
    ("pdf", {}),
    ("svg", {}),
]:
    output_path = OUT_DIR / f"Fig2_revised_review.{ext}"
    fig.savefig(
        output_path,
        facecolor="white",
        **kwargs,
    )
    print(f"Saved: {output_path}")

preview_path = OUT_DIR / "Fig2_revised_preview.png"
fig.savefig(preview_path, dpi=230, facecolor="white")
print(f"Saved: {preview_path}")

plt.close(fig)
print("Fig. 2 complete.")

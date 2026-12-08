# -*- coding: utf-8 -*-
"""Fig. S1: residue composition at the 16 nominated sites in the three sequence groups.

Reads results/figure_source_data/FigS1_profile_composition.csv and writes
outputs/figS1/. Bars carry residue letters above a 0.10 frequency threshold.
"""
import io
import math
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7,
    "axes.linewidth": 0.8, "legend.frameon": False,
})

ROOT = os.environ.get("RPMASANLE_ROOT") or os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUT_CSV = os.path.join(ROOT, "results", "figure_source_data",
                         "FigS1_profile_composition.csv")
_OUT = os.path.join(ROOT, "outputs", "figS1")
os.makedirs(_OUT, exist_ok=True)
C_HUMAN, C_ENS, C_OTHER = "#6B8EC4", "#DD8452", "#D9D9D9"
SITES = ["SP_8", "HA1_54", "HA1_129", "HA1_130", "HA1_137", "HA1_156", "HA1_161",
         "HA1_185", "HA1_186", "HA1_189", "HA1_224", "HA1_250", "HA1_259",
         "HA1_308", "HA2_91", "HA2_179"]
REF = {"SP_8": "L", "HA1_54": "K", "HA1_129": "N", "HA1_130": "K", "HA1_137": "P",
       "HA1_156": "N", "HA1_161": "L", "HA1_185": "S", "HA1_186": "A",
       "HA1_189": "Q", "HA1_224": "E", "HA1_250": "V", "HA1_259": "R",
       "HA1_308": "K", "HA2_91": "I", "HA2_179": "E"}
CONV = {"HA1_224", "HA1_250"}
GROUPS = ["Human (source)", "Divergent ensemble", "Swine (source)"]

df = pd.read_csv(INPUT_CSV)


def text_color_on(hx):
    h = hx.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "black" if (0.299 * r + 0.587 * g + 0.114 * b) > 140 else "white"


def dominant(counter):
    cand = {a: n for a, n in counter.items() if a not in ("-", "X", "?", "*")}
    return max(cand.items(), key=lambda kv: kv[1])[0]


cols = 4
rowsn = math.ceil(len(SITES) / cols)
fig, axes = plt.subplots(rowsn, cols, figsize=(7.2, 1.72 * rowsn + 0.5))
axes_flat = axes.flatten()
bottom_idx = {min(len(SITES) - 1, (rowsn - 1) * cols + c) for c in range(cols)}
for i, site in enumerate(SITES):
    ax = axes_flat[i]
    sub = df[df.site == site]
    counters = {g: dict(zip(sub[sub["group"] == g].residue, sub[sub["group"] == g]["count"]))
                for g in GROUPS}
    h_dom = dominant(counters[GROUPS[0]])
    e_dom = dominant(counters[GROUPS[1]])
    for gi, g in enumerate(GROUPS):
        counter = counters[g]
        tot = sum(counter.values())
        bottom = 0.0
        for aa, cnt in sorted(counter.items(), key=lambda kv: -kv[1]):
            fr = cnt / tot
            color = C_HUMAN if aa == h_dom else (C_ENS if aa == e_dom else C_OTHER)
            ax.bar(gi, fr, bottom=bottom, width=0.72, color=color,
                   edgecolor="black", lw=0.4, zorder=3)
            if fr >= 0.10:
                ax.text(gi, bottom + fr / 2, "Del" if aa == "-" else aa, ha="center",
                        va="center", fontsize=6.0, fontweight="bold", zorder=4,
                        color=text_color_on(color),
                        path_effects=[pe.withStroke(linewidth=1.2, foreground="white"
                                                    if text_color_on(color) == "black"
                                                    else "none")])
            bottom += fr
    ax.set_title(f"{site}\n(CA07 ref: {REF[site]})", fontsize=7.0, fontweight="bold", pad=3)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_xticks([0, 1, 2])
    if i in bottom_idx:
        ax.set_xticklabels(["Human\n(source)", "Divergent\nensemble", "Swine\n(source)"],
                           fontsize=5.8)
    else:
        ax.set_xticklabels([])
    ax.tick_params(axis="y", labelsize=6)
    if i % cols != 0:
        ax.set_yticklabels([])
    if site in CONV:
        ax.spines["bottom"].set_color(C_ENS)
        ax.spines["bottom"].set_linewidth(2.2)
for j in range(len(SITES), len(axes_flat)):
    fig.delaxes(axes_flat[j])
fig.supylabel("residue frequency", fontsize=7, x=0.012)
handles = [mpatches.Patch(fc=C_HUMAN, ec="black", lw=0.5, label="dominant in human source"),
           mpatches.Patch(fc=C_ENS, ec="black", lw=0.5, label="dominant in divergent ensemble"),
           mpatches.Patch(fc=C_OTHER, ec="black", lw=0.5, label="other residues")]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, 0.005), ncol=3,
           frameon=False, fontsize=6.4)
fig.subplots_adjust(left=0.055, right=0.995, top=0.965, bottom=0.105, wspace=0.28,
                    hspace=0.72)
stem = os.path.join(_OUT, "Fig4S_profile_full16")
for ext, kw in (("png", dict(dpi=600)), ("pdf", {}), ("svg", {})):
    fig.savefig(f"{stem}.{ext}", bbox_inches="tight", **kw)
print("saved outputs/figS1/Fig4S_profile_full16.{png,pdf,svg}")

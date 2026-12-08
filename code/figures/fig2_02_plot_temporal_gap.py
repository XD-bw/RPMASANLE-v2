# -*- coding: utf-8 -*-
"""
Temporal gap stress test: plot the Pure Baseline and RPMASANLE curves.

Reads gap_results.csv (produced by 10_temporal_gap_stress.py) and draws one figure with two
panels: absolute macro-F1 against the temporal gap on the left (error bars are
the population SD across seeds) and the drop relative to gap=1 in percentage
points on the right (shaded band = ±SD). The figure is written as PNG (raster
preview) and PDF (vector) into the curves directory.

Usage: python fig2_02_plot_temporal_gap.py [--english] [--show-seeds] [--dpi 600]
"""

import argparse
import os
import sys
import unicodedata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Windows consoles often use a GBK code page, which cannot encode the ± and ²
# characters printed by the tables below; use UTF-8 console output when possible.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError, OSError):
        pass

PROJ = os.environ.get("RPMASANLE_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.path.join(PROJ, "data")
OUT_ROOT = os.path.join(PROJ, "outputs")

# The gap table is produced by 10_temporal_gap_stress.py under outputs/gap_stress/.
# The copy shipped with the repository (results/baselines/gap/) is used when the
# pipeline output is absent, so the figure can be replotted from the package alone.
PIPELINE_CSV = os.path.join(OUT_ROOT, "gap_stress", "gap_results.csv")
SHIPPED_CSV = os.path.join(PROJ, "results", "baselines", "gap", "gap_results.csv")
CSV_FILE = PIPELINE_CSV if os.path.exists(PIPELINE_CSV) else SHIPPED_CSV
OUT_DIR = os.path.join(OUT_ROOT, "gap_stress", "curves")
OUT_NAME = "fig_gap_baseline_vs_rpmasanle"

STYLE = {
    "RPMASANLE": dict(label="RPMASANLE (Full)", label_en="RPMASANLE (Full)",
                      color="#1f4fd8", marker="o", ls="-", lw=2.8, ms=9),
    "baseline":  dict(label="Pure Baseline", label_en="Pure Baseline",
                      color="#d62728", marker="s", ls="-", lw=2.4, ms=8),
}
ORDER = ["RPMASANLE", "baseline"]

TEXT = dict(xlabel="Temporal gap (years)", ylabel="Target macro-F1",
            drop="Drop from gap=1 (pp)",
            ta="(a) Absolute performance vs gap",
            tb="(b) Degradation relative to gap=1")

def log(m=""):
    print(m, flush=True)

def _disp_w(s):
    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1
               for c in str(s))

def print_grid(headers, rows):
    headers = [str(h) for h in headers]
    rows = [[str(c) for c in r] for r in rows]
    if not rows:
        return
    aligns = ["left"] + ["right"] * (len(headers) - 1)
    w = [_disp_w(h) for h in headers]
    for r in rows:
        for j, c in enumerate(r):
            w[j] = max(w[j], _disp_w(c))

    def render(cells):
        out = []
        for j, c in enumerate(cells):
            pad = " " * max(0, w[j] - _disp_w(c))
            out.append(c + pad if aligns[j] == "left" else pad + c)
        return "  ".join(out).rstrip()

    log(render(headers))
    log(render(["-" * w[j] for j in range(len(headers))]))
    for r in rows:
        log(render(r))

def pop_sd(s):
    return float(np.asarray(s, dtype=float).std(ddof=0))

def setup_font(english):
    plt.rcParams["axes.unicode_minus"] = False
    if english:
        plt.rcParams["font.family"] = "DejaVu Sans"
    else:
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                           "SimSun", "DejaVu Sans"]
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

def load(csv_file):
    if not os.path.exists(csv_file):
        raise SystemExit(
            f"Result file not found: {csv_file}\n"
            f"Generate it with 10_temporal_gap_stress.py "
            f"(writes outputs/gap_stress/gap_results.csv), or pass the copy\n"
            f"shipped with the repository, e.g.\n"
            f"  python code/figures/fig2_02_plot_temporal_gap.py "
            f"--csv results/baselines/gap/gap_results.csv --english")
    df = pd.read_csv(csv_file)
    need = {"model", "gap", "seed", "macro_F1"}
    miss = need - set(df.columns)
    if miss:
        raise SystemExit(f"CSV is missing columns: {sorted(miss)}")
    df["gap"] = df["gap"].astype(int)
    df = df[df["model"].isin(ORDER)].copy()
    if df.empty:
        raise SystemExit(f"The CSV does not contain the two models in {ORDER}, "
                         f"it contains: {sorted(pd.read_csv(csv_file).model.unique())}")
    return df

def aggregate(df):
    rows = []
    for (model, gap), g in df.groupby(["model", "gap"]):
        rows.append({"model": model, "gap": int(gap), "n_seeds": g["seed"].nunique(),
                     "mean": float(g["macro_F1"].mean()),
                     "sd": pop_sd(g["macro_F1"])})
    return pd.DataFrame(rows).sort_values(["model", "gap"]).reset_index(drop=True)

def main():
    ap = argparse.ArgumentParser(description="Plot the gap curves of baseline vs RPMASANLE")
    ap.add_argument("--csv", default=CSV_FILE)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--name", default=OUT_NAME)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--english", action="store_true")
    ap.add_argument("--show-seeds", action="store_true")
    args = ap.parse_args()

    T = TEXT
    setup_font(args.english)
    os.makedirs(args.out, exist_ok=True)

    df = load(args.csv)
    agg = aggregate(df)
    gaps = sorted(agg["gap"].unique())
    gmin = min(gaps)

    log(f"[Loaded] {args.csv}  rows={len(df)}  models={sorted(df.model.unique())}  "
        f"seeds={sorted(df.seed.unique())}")

    log("\nPerformance-gap curves (macro-F1, mean ± population SD across seeds)")
    rows = []
    for m in ORDER:
        g = agg[agg.model == m].sort_values("gap")
        if g.empty:
            continue
        row = [STYLE[m]["label"]]
        for gap in gaps:
            gg = g[g.gap == gap]
            row.append(f"{gg['mean'].iloc[0]:.4f} ± {gg['sd'].iloc[0]:.4f}"
                       if not gg.empty else "-")
        rows.append(row)
    print_grid(["Model"] + [f"gap={g}" for g in gaps], rows)

    log("\nDegradation metrics")
    rows = []
    for m in ORDER:
        g = agg[agg.model == m].sort_values("gap")
        if len(g) < 2:
            continue
        x = g["gap"].to_numpy(float)
        y = g["mean"].to_numpy(float)
        A = np.vstack([x, np.ones_like(x)]).T
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        pred = A @ coef
        r2 = (1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
              if y.std() > 0 else float("nan"))
        rows.append([STYLE[m]["label"], f"{coef[0] * 100:+.2f}", f"{r2:.3f}",
                     f"{(y[0] - y[-1]) * 100:+.2f}", f"{g['sd'].mean():.4f}",
                     f"{y.min():.4f}"])
    print_grid(["Model", "Slope pt/year", "R²", f"Total drop gap{gmin}→gap{gaps[-1]}",
                "Mean cross-seed SD", "Worst level"], rows)

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9), dpi=args.dpi)
    base = {}
    for m in ORDER:
        g = agg[agg.model == m].sort_values("gap")
        if g.empty:
            continue
        base[m] = float(g.loc[g["gap"] == gmin, "mean"].iloc[0])

    for ax, mode in zip(axes, ("abs", "drop")):
        for m in ORDER:
            g = agg[agg.model == m].sort_values("gap")
            if g.empty:
                continue
            st = STYLE[m]
            x = g["gap"].to_numpy(float)
            mean = g["mean"].to_numpy(float)
            sd = g["sd"].to_numpy(float)
            y = mean if mode == "abs" else (mean - base[m]) * 100
            e = sd if mode == "abs" else sd * 100
            lab = st["label_en"] if args.english else st["label"]

            if args.show_seeds:
                for _, sdf in df[df.model == m].groupby("seed"):
                    sdf = sdf.sort_values("gap")
                    yy = sdf["macro_F1"].to_numpy(float)
                    if mode == "drop":
                        yy = (yy - base[m]) * 100
                    ax.plot(sdf["gap"].to_numpy(float), yy, color=st["color"],
                            alpha=0.18, lw=0.9, zorder=1)

            ax.errorbar(x, y, yerr=e, color=st["color"], marker=st["marker"],
                        ls=st["ls"], lw=st["lw"], ms=st["ms"], capsize=4.5,
                        elinewidth=1.5, capthick=1.5, label=lab, zorder=5)
            ax.annotate(f"{y[-1]:+.2f}" if mode == "drop" else f"{y[-1]:.4f}",
                        (x[-1], y[-1]), xytext=(8, -2),
                        textcoords="offset points", fontsize=9.5,
                        color=st["color"], fontweight="bold", va="center")

        if mode == "drop":
            ax.axhline(0, color="black", lw=0.9, zorder=0)
            for m in ORDER:
                g = agg[agg.model == m].sort_values("gap")
                if g.empty:
                    continue
                x = g["gap"].to_numpy(float)
                y = (g["mean"].to_numpy(float) - base[m]) * 100
                ax.fill_between(x, y - g["sd"].to_numpy(float) * 100,
                                y + g["sd"].to_numpy(float) * 100,
                                color=STYLE[m]["color"], alpha=0.15, zorder=0)

        ax.set_xticks(gaps)
        ax.set_xlabel(T["xlabel"], fontsize=11.5)
        ax.set_ylabel(T["ylabel"] if mode == "abs" else T["drop"], fontsize=11.5)
        ax.set_title(T["ta"] if mode == "abs" else T["tb"],
                     fontsize=13, fontweight="bold")
        ax.margins(x=0.12)

    axes[0].legend(frameon=False, fontsize=11, loc="lower left")
    fig.tight_layout()

    png = os.path.join(args.out, f"{args.name}.png")
    pdf = os.path.join(args.out, f"{args.name}.pdf")
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    agg.to_csv(os.path.join(args.out, f"{args.name}_data.csv"), index=False,
               encoding="utf-8-sig")
    log(f"\n[Saved] {png}")
    log(f"[Saved] {pdf}")
    log(f"[Saved] {os.path.join(args.out, args.name + '_data.csv')}")

if __name__ == "__main__":
    main()
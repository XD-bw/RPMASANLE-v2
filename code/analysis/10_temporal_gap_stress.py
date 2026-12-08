# -*- coding: utf-8 -*-
"""
Temporal gap stress test (gap = 1/2/3/4/5/6/7): baseline vs RPMASANLE, reporting
per-class Precision / Recall / F1 for a fixed 2022-2026 test window and a training
window that starts at 2009 and ends at 2022 - gap (see GAP_TO_END).

Protocol follows 03_train_rpmasanle.py: all source samples of the window (no validation
fold), best epoch by full source-domain macro-F1, AdamW(1e-4, wd=1e-2) with cosine
annealing; RPMASANLE adds LMMD (weight 1.0) and an entropy term (weight 0.1).
Existing checkpoints are reused, so a partial run such as --gaps 5,6,7 keeps earlier
results and the output tables always cover the merged set of gaps.

Caveat: model.eval() must run before scoring a reused checkpoint, otherwise that
source forward pass updates the BatchNorm running statistics and distorts the target
evaluation (about -0.9 pt macro-F1 for RPMASANLE at gap=1).

Usage: python 10_temporal_gap_stress.py [--gaps 5,6,7] [--eval-only] [--force-train]
"""

import argparse
import glob
import itertools
import json
import os
import random
import time
import unicodedata

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

# Relocate the whole project by setting RPMASANLE_ROOT.
PROJ = os.environ.get("RPMASANLE_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.path.join(PROJ, "data")
OUT_ROOT = os.path.join(PROJ, "outputs")

CSV_FILE = os.path.join(DATA_ROOT, "final_sampled_data_GISAID.csv")
FEATURE_DIR = os.path.join(OUT_ROOT, "features_output_GISAID")
CKPT_DIR = os.path.join(OUT_ROOT, "checkpoints_gisaid")
RESULT_DIR = os.path.join(OUT_ROOT, "gap_stress")

LABELS = ["Human", "Swine", "Avian"]
NUM_CLASSES = 3

# ---- Splits ----
SOURCE_START = 2009                 # start of the training window (fixed)
TEST_START, TEST_END = 2022, 2026   # test window (fixed)

# gap -> last year of the training window
GAP_TO_END = {
    1: 2021,
    2: 2020,
    3: 2019,
    4: 2018,
    5: 2017,
    6: 2016,
    7: 2015,
    # 8: 2014,      # deeper gap (the training set drops to 2446 samples)
}

DEFAULT_GAPS = sorted(GAP_TO_END)   # by default every gap of the dictionary is run
SEEDS = [53, 554, 2026, 996, 127]   # 5 seeds (the same as in the training script)

# ---- Training hyperparameters (must match the training script) ----
BATCH_SIZE = 32
EPOCHS = 100
LR = 1e-4
WEIGHT_DECAY = 1e-2
LMMD_WEIGHT = 1.0
LAMBDA_GAMMA = -10
ENTROPY_WEIGHT = 0.1
MHA_HEADS = 4
DROPOUT = 0.3
BOTTLENECK_DIM = 256
LAYER_WEIGHTS = {"sf1": 0.3, "sf2": 0.7}

MODELS = {
    "baseline":  {"use_residual": False, "use_lmmd": False},
    "RPMASANLE": {"use_residual": True,  "use_lmmd": True},
}

MODEL_TITLES = {                     # affects the displayed output only
    "baseline":  "Pure Baseline",
    "RPMASANLE": "RPMASANLE (Full)",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(m=""):
    print(m, flush=True)


def banner(t, ch="=", w=100):
    log("\n" + ch * w)
    log(t)
    log(ch * w)


def _disp_w(s):
    """Display width: CJK characters count as 2 columns so tables line up."""
    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1
               for c in str(s))


def print_grid(headers, rows, aligns=None):
    """Print a fixed-width table (first column left aligned, the rest right aligned)."""
    headers = [str(h) for h in headers]
    rows = [[str(c) for c in r] for r in rows]
    if not rows:
        return
    aligns = aligns or (["left"] + ["right"] * (len(headers) - 1))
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
    for r in rows:
        log(render(r))


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# 2. Model (line for line equivalent to 03_train_rpmasanle.py)
class FinalMHANet(nn.Module):
    def __init__(self, input_dim=1280, num_classes=NUM_CLASSES, use_residual=True):
        super().__init__()
        self.use_residual = use_residual
        self.input_proj = nn.Sequential(nn.Linear(input_dim, 512), nn.LayerNorm(512),
                                        nn.ReLU())
        self.mha = nn.MultiheadAttention(embed_dim=512, num_heads=MHA_HEADS,
                                         batch_first=True, dropout=0.1)
        self.bottleneck = nn.Sequential(
            nn.Linear(512, BOTTLENECK_DIM), nn.BatchNorm1d(BOTTLENECK_DIM),
            nn.ReLU(), nn.Dropout(DROPOUT))
        self.classifier = nn.Linear(BOTTLENECK_DIM, num_classes)

    def forward(self, x):
        proj = self.input_proj(x)
        p = proj.unsqueeze(1)
        attn_out, _ = self.mha(p, p, p)
        f_attn = attn_out.squeeze(1)
        if self.use_residual:
            f_attn = f_attn + proj
        f2 = self.bottleneck(f_attn)
        return f_attn, f2, self.classifier(f2)


class LMMDLoss(nn.Module):
    """Line for line identical to the LMMDLoss in 03_train_rpmasanle.py."""

    def __init__(self, num_class):
        super().__init__()
        self.num_class = num_class

    def gaussian_kernel(self, source, target, kernel_mul=2.0, kernel_num=5):
        n_samples = int(source.size()[0]) + int(target.size()[0])
        total = torch.cat([source, target], dim=0)
        t0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)),
                                       int(total.size(1)))
        t1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)),
                                       int(total.size(1)))
        L2 = ((t0 - t1) ** 2).sum(2)
        bandwidth = torch.sum(L2.detach()) / (n_samples ** 2 - n_samples)
        bandwidth /= kernel_mul ** (kernel_num // 2)
        bl = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
        return sum(torch.exp(-L2 / b) for b in bl)

    def forward(self, source, target, s_label, t_probs):
        bs = source.size()[0]
        kernels = self.gaussian_kernel(source, target)
        s_sca = torch.zeros(bs, self.num_class).to(source.device).scatter_(
            1, s_label.long().view(-1, 1), 1)
        s_sum = torch.sum(s_sca, dim=0) + 1e-10
        t_sum = torch.sum(t_probs, dim=0) + 1e-10
        w_s, w_t = s_sca / s_sum, t_probs / t_sum
        w_ss = torch.matmul(w_s, w_s.t())
        w_tt = torch.matmul(w_t, w_t.t())
        w_st = torch.matmul(w_s, w_t.t())
        return (torch.sum(w_ss * kernels[:bs, :bs])
                + torch.sum(w_tt * kernels[bs:, bs:])
                - 2 * torch.sum(w_st * kernels[:bs, bs:]))


# 3. Data loading and splitting
def load_all():
    """Return (src_df, Xs, ys, Xt, yt); row order follows the .pt files."""
    if not os.path.exists(CSV_FILE):
        raise FileNotFoundError(f"CSV not found: {CSV_FILE}")
    df = pd.read_csv(CSV_FILE)
    if "uid" in df.columns:
        df["_n"] = df["uid"].astype(str).str.extract(r"(\d+)$").astype(int)
        df = df.sort_values("_n", kind="stable").drop(columns=["_n"])
    df = df.reset_index(drop=True)

    src = df[df.domain == "source"].reset_index(drop=True)
    tgt = df[df.domain == "target"].reset_index(drop=True)

    s_pt = torch.load(os.path.join(FEATURE_DIR, "source_features.pt"), map_location="cpu")
    t_pt = torch.load(os.path.join(FEATURE_DIR, "target_features.pt"), map_location="cpu")
    Xs, ys = s_pt["features"].float(), s_pt["labels"].long()
    Xt, yt = t_pt["features"].float(), t_pt["labels"].long()

    h2l = {"human": 0, "swine": 1, "avian": 2}
    y_src_csv = torch.tensor(src.host.str.lower().map(h2l).to_numpy(), dtype=torch.long)
    y_tgt_csv = torch.tensor(tgt.host.str.lower().map(h2l).to_numpy(), dtype=torch.long)

    if not (len(Xs) == len(src) and torch.equal(ys, y_src_csv)):
        raise RuntimeError("source row order/labels do not match the CSV; rows would be misaligned, aborting")
    if not (len(Xt) == len(tgt) and torch.equal(yt, y_tgt_csv)):
        raise RuntimeError("target row order/labels do not match the CSV; rows would be misaligned, aborting")

    log(f"[data] source n={len(src)} years {src.year.min()}-{src.year.max()}  "
        f"H/S/A={np.bincount(ys.numpy(), minlength=3).tolist()}")
    log(f"[data] target n={len(tgt)} years {tgt.year.min()}-{tgt.year.max()}  "
        f"H/S/A={np.bincount(yt.numpy(), minlength=3).tolist()}")
    log(f"[data] row order/labels alignment check passed")
    return src, Xs, ys, Xt, yt


def window_idx(src, start, end):
    m = (src.year >= start) & (src.year <= end)
    return np.nonzero(m.to_numpy())[0]


def self_check(src):
    banner("Split self-check", ch="-")
    sigs = {}
    ns = []
    for gap in sorted(GAP_TO_END):
        end = GAP_TO_END[gap]
        idx = window_idx(src, SOURCE_START, end)
        y = src.host.iloc[idx].str.lower().map(
            {"human": 0, "swine": 1, "avian": 2}).to_numpy()
        key = (len(idx), int(idx.sum()), int(y.sum()))
        sigs[gap] = key
        ns.append(len(idx))
        log(f"  gap={gap}: train {SOURCE_START}-{end}  n={len(idx):5d}  "
            f"H/S/A={np.bincount(y, minlength=3).tolist()}  "
            f"(test {TEST_START}-{TEST_END})")
    assert len(set(sigs.values())) == len(sigs), f"there are duplicate training windows: {sigs}"
    log("   the training windows of all gaps are distinct")
    assert ns == sorted(ns, reverse=True), f"training sample counts are not monotonically decreasing: {ns}"
    log(f"   training sample counts decrease monotonically with gap: {ns}")


# 4. Training and evaluation
def train_one_run(seed, model_name, Xs_tr, ys_tr, Xt_te, yt_te,
                  ckpt_path, epochs=EPOCHS):
    spec = MODELS[model_name]
    set_seed(seed)

    s_loader = DataLoader(TensorDataset(Xs_tr, ys_tr), batch_size=BATCH_SIZE,
                          shuffle=True, drop_last=True)
    t_loader = DataLoader(TensorDataset(Xt_te, yt_te), batch_size=BATCH_SIZE,
                          shuffle=True, drop_last=True)

    model = FinalMHANet(input_dim=Xs_tr.shape[1],
                        use_residual=spec["use_residual"]).to(DEVICE)
    lmmd_fn = LMMDLoss(num_class=NUM_CLASSES)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    from sklearn.metrics import f1_score
    best_src_f1, best_ep = -1.0, -1

    for epoch in range(epochs):
        model.train()
        p = epoch / epochs
        lambd = 2 / (1 + np.exp(LAMBDA_GAMMA * p)) - 1
        zipper = (zip(s_loader, itertools.cycle(t_loader))
                  if len(s_loader) > len(t_loader)
                  else zip(itertools.cycle(s_loader), t_loader))

        for (s_x, s_y), (t_x, _) in zipper:
            s_x, s_y, t_x = s_x.to(DEVICE), s_y.to(DEVICE), t_x.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            sf1, sf2, sout = model(s_x)
            tf1, tf2, tout = model(t_x)

            loss = F.cross_entropy(sout, s_y)
            if spec["use_lmmd"]:
                t_probs = F.softmax(tout, dim=1)
                l_mha = lmmd_fn(sf1, tf1, s_y, t_probs)
                l_bot = lmmd_fn(sf2, tf2, s_y, t_probs)
                lmmd_l = LAYER_WEIGHTS["sf1"] * l_mha + LAYER_WEIGHTS["sf2"] * l_bot
                ent = -torch.mean(torch.sum(t_probs * torch.log(t_probs + 1e-9), dim=1))
                loss = loss + LMMD_WEIGHT * lambd * lmmd_l + ENTROPY_WEIGHT * ent
            loss.backward()
            opt.step()
        sched.step()

        # Protocol: pick the best epoch by full source-domain F1 (model.eval() runs
        # before this forward pass, so the BN statistics are not polluted)
        model.eval()
        with torch.no_grad():
            _, _, out_s = model(Xs_tr.to(DEVICE))
            f1_s = f1_score(ys_tr.numpy(), out_s.max(1)[1].cpu().numpy(),
                            average="macro", zero_division=0)
        if f1_s > best_src_f1:
            best_src_f1, best_ep = float(f1_s), epoch
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    return model, best_src_f1, best_ep


def compute_metrics(model, Xt, yt, src_f1, best_ep, tag):
    """Run inference and compute per-class P/R/F1."""
    model.eval()
    with torch.no_grad():
        _, _, out = model(Xt.to(DEVICE))
        pred = out.max(1)[1].cpu().numpy()
    y_true = yt.numpy()
    p, r, f, sup = precision_recall_fscore_support(
        y_true, pred, labels=list(range(NUM_CLASSES)), zero_division=0)
    row = {"model": tag, "src_f1": src_f1, "best_epoch": best_ep}
    for i, lab in enumerate(LABELS):
        row[f"{lab}_P"] = float(p[i])
        row[f"{lab}_R"] = float(r[i])
        row[f"{lab}_F1"] = float(f[i])
        row[f"{lab}_n"] = int(sup[i])
    row["macro_P"] = float(p.mean())
    row["macro_R"] = float(r.mean())
    row["macro_F1"] = float(f.mean())
    return row


def main():
    ap = argparse.ArgumentParser(
        description="temporal gap stress test (reports per-class P/R/F1)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--gaps", default=",".join(str(g) for g in DEFAULT_GAPS),
                    help="gaps to run, comma separated; each must be defined in GAP_TO_END")
    ap.add_argument("--models", default=",".join(MODELS.keys()))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--out", default=RESULT_DIR)
    ap.add_argument("--eval-only", action="store_true",
                    help="only evaluate existing weights, never train")
    ap.add_argument("--force-train", action="store_true",
                    help="ignore existing weights and retrain everything")
    args = ap.parse_args()

    gaps = [int(g) for g in args.gaps.split(",") if g.strip()]
    for g in gaps:
        if g not in GAP_TO_END:
            raise SystemExit(f"gap={g} is not defined in GAP_TO_END; add it first")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    ckpt_out = os.path.join(args.out, "checkpoints")
    os.makedirs(ckpt_out, exist_ok=True)

    banner("Temporal gap stress test")
    log(f"device : {DEVICE}")
    log(f"split  : train {SOURCE_START}-<end>  ->  test {TEST_START}-{TEST_END}")
    log(f"gaps   : {gaps}  mapping={ {g: GAP_TO_END[g] for g in gaps} }")
    log(f"models : {models}")
    log(f"seeds  : {seeds}")
    log(f"epochs : {args.epochs}")
    log(f"output : {args.out}")

    src, Xs, ys, Xt, yt = load_all()
    self_check(src)

    all_rows = []
    t_start = time.time()
    for gap in gaps:
        end = GAP_TO_END[gap]
        tr_idx = window_idx(src, SOURCE_START, end)
        Xs_tr, ys_tr = Xs[tr_idx], ys[tr_idx]
        banner(f"gap = {gap}  train window {SOURCE_START}-{end} ({len(tr_idx)} rows)"
               f"  ->  test window {TEST_START}-{TEST_END}")

        for model_name in models:
            for seed in seeds:
                t0 = time.time()
                trial_idx = SEEDS.index(seed) if seed in SEEDS else None

                # ---- prefer reusing the trained checkpoints (gap=1) ----
                origin = None
                ckpt = None
                if not args.force_train and gap == 1 and trial_idx is not None:
                    cand = os.path.join(CKPT_DIR,
                                        f"trial_{trial_idx}_{model_name}.pth")
                    if os.path.exists(cand):
                        ckpt, origin = cand, "04_ckpt"
                # ---- otherwise reuse checkpoints from an earlier run of this script ----
                if ckpt is None:
                    cand = os.path.join(ckpt_out, f"gap{gap}_{model_name}_s{seed}.pth")
                    if os.path.exists(cand) and not args.force_train:
                        ckpt, origin = cand, "reused"

                spec = MODELS[model_name]

                if ckpt is not None:
                    model = FinalMHANet(input_dim=Xs.shape[1],
                                        use_residual=spec["use_residual"]).to(DEVICE)
                    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
                    #  Must come before the forward pass: a newly built Module defaults to
                    #   training=True, so without switching to eval this source forward pass
                    #   would update the BatchNorm running_mean/running_var and pollute the
                    #   later target evaluation.
                    model.eval()
                    with torch.no_grad():
                        _, _, out_s = model(Xs_tr.to(DEVICE))
                        from sklearn.metrics import f1_score
                        src_f1 = float(f1_score(
                            ys_tr.numpy(), out_s.max(1)[1].cpu().numpy(),
                            average="macro", zero_division=0))
                    best_ep = -1
                else:
                    if args.eval_only:
                        log(f"  [skip] gap={gap} {model_name} seed={seed} "
                            f"no checkpoint available (--eval-only)")
                        continue
                    new_ckpt = os.path.join(ckpt_out,
                                            f"gap{gap}_{model_name}_s{seed}.pth")
                    model, src_f1, best_ep = train_one_run(
                        seed, model_name, Xs_tr, ys_tr, Xt, yt, new_ckpt,
                        epochs=args.epochs)
                    origin = "newly_trained"

                row = compute_metrics(model, Xt, yt, src_f1, best_ep, model_name)
                row.update({"gap": gap, "train_window": f"{SOURCE_START}-{end}",
                            "n_train": int(len(tr_idx)), "seed": seed,
                            "origin": origin,
                            "seconds": round(time.time() - t0, 1)})
                all_rows.append(row)
                log(f"  >> gap={gap} {model_name:10s} seed={seed:5d} | "
                    f"src_F1={src_f1:.4f} | macroF1={row['macro_F1']:.4f} | "
                    f"Human R={row['Human_R']:.4f} | {origin} | "
                    f"{row['seconds']}s | {len(all_rows)} runs done, elapsed "
                    f"{(time.time()-t_start)/60:.1f} min")

    # Merge the existing gap_results.csv: every (gap, model, seed) that is not rerun here
    #   is kept, so after --gaps 5,6,7 the final table covers the full range 1-7.
    prev_path = os.path.join(args.out, "gap_results.csv")
    prev_rows = []
    if os.path.exists(prev_path):
        prev = pd.read_csv(prev_path)
        new_keys = {(int(r["gap"]), str(r["model"]), int(r["seed"]))
                    for r in all_rows}
        prev_rows = [r for r in prev.to_dict("records")
                     if (int(r["gap"]), str(r["model"]), int(r["seed"]))
                     not in new_keys]
        log(f"\n[merge] reading existing {prev_path}")
        log(f"       {len(prev)} rows on disk -> keeping {len(prev_rows)} rows"
            f" ({len(prev) - len(prev_rows)} rows rerun here are replaced by the new results)")
        log(f"       {len(all_rows)} new rows from this run -> "
            f"{len(prev_rows) + len(all_rows)} rows in total")
    else:
        log(f"\n[merge] no existing results ({prev_path} does not exist), using this run only")

    df = pd.DataFrame(prev_rows + all_rows)
    if df.empty:
        log("\nNo results.")
        return

    # column order
    cols = (["gap", "train_window", "n_train", "model", "seed", "origin",
             "src_f1", "best_epoch"] +
            [f"{l}_{m}" for l in LABELS for m in ("P", "R", "F1", "n")] +
            ["macro_P", "macro_R", "macro_F1", "seconds"])
    df = df[[c for c in cols if c in df.columns]]
    df["gap"] = df["gap"].astype(int)
    df["seed"] = df["seed"].astype(int)
    df = df.sort_values(["gap", "model", "seed"]).reset_index(drop=True)
    df.to_csv(os.path.join(args.out, "gap_results.csv"), index=False,
              encoding="utf-8-sig")

    # gaps covered by the final table (= the existing ones union this run)
    all_gaps = sorted(df["gap"].unique().tolist())
    if set(all_gaps) != set(gaps):
        log(f"\n[note] this run only covered {gaps}; "
            f"the final table covers {all_gaps} (including earlier results)")

    # Output section (5-seed mean ± SD only)
    def ms(v):
        """Sequence -> mean ± population SD"""
        v = np.asarray(v, dtype=float)
        return f"{v.mean():.4f} ± {v.std(ddof=0):.4f}"

    def agg(g):
        """Compute per seed first, then aggregate across seeds."""
        h = g["Human_F1"].to_numpy(dtype=float)
        s = g["Swine_F1"].to_numpy(dtype=float)
        a = g["macro_F1"].to_numpy(dtype=float)
        hs = (h + s) / 2.0
        return {"H": (h.mean(), h.std(ddof=0)),
                "S": (s.mean(), s.std(ddof=0)),
                "HS": (hs.mean(), hs.std(ddof=0)),
                "A": (a.mean(), a.std(ddof=0))}

    def msd(t):
        return f"{t[0]:.4f} ± {t[1]:.4f}"

    titles = {m: f"{i + 1}. {MODEL_TITLES.get(m, m)}"
              for i, m in enumerate(models)}

    # ---- one block per (gap x model): detailed statistics (5-seed mean ± SD) ----
    banner("Temporal gap stress test - detailed statistics (5 independent runs, mean ± SD)")
    for gap in all_gaps:
        sub = df[df["gap"] == gap]
        if sub.empty:
            continue
        n_tr = int(sub["n_train"].iloc[0])
        win = sub["train_window"].iloc[0]
        for model_name in models:
            g = sub[sub["model"] == model_name]
            if g.empty:
                continue
            log("")
            log(f">> config: [gap={gap} | train window {win} ({n_tr} rows) | "
                f"{titles[model_name]}] detailed statistics (based on {len(g)} independent runs)")
            rows = [[lab, ms(g[f"{lab}_P"]), ms(g[f"{lab}_R"]),
                     ms(g[f"{lab}_F1"])] for lab in LABELS]
            rows.append(["macro", ms(g["macro_P"]), ms(g["macro_R"]),
                         ms(g["macro_F1"])])
            print_grid(["", "Precision (Mean±SD)", "Recall (Mean±SD)",
                        "F1-score (Mean±SD)"], rows)

    # ---- FINAL SUMMARY: composite gain table (up to H&S Avg F1) ----
    entries = []
    for gap in all_gaps:
        for model_name in models:
            g = df[(df["gap"] == gap) & (df["model"] == model_name)]
            if not g.empty:
                entries.append((gap, model_name, len(g), agg(g)))

    if entries:
        base_gap, base_model, _, base = entries[0]
        banner("FINAL SUMMARY: COMPOSITE GAIN ANALYSIS - GISAID GAP STRESS")
        log(f"baseline = gap={base_gap} with {MODEL_TITLES.get(base_model, base_model)}"
            f" (first config, Gain = +0.00%); Gain = F1 difference from the baseline x 100")
        rows = []
        for gap, model_name, n, a in entries:
            rows.append([
                f"gap={gap} · {MODEL_TITLES.get(model_name, model_name)}",
                msd(a["H"]), f"{(a['H'][0] - base['H'][0]) * 100:+.2f}%",
                msd(a["S"]), f"{(a['S'][0] - base['S'][0]) * 100:+.2f}%",
                msd(a["HS"]), f"{(a['HS'][0] - base['HS'][0]) * 100:+.2f}%"])
        print_grid(["Config", "Human F1", "Human Gain", "Swine F1", "Swine Gain",
                    "H&S Avg F1", "H&S Gain"], rows)
        # the All 3 columns are written to the CSV as well
        pd.DataFrame(
            [{"gap": g, "model": m, "n_seeds": n,
              "Human_F1": f"{a['H'][0]:.4f}", "Human_SD": f"{a['H'][1]:.4f}",
              "Swine_F1": f"{a['S'][0]:.4f}", "Swine_SD": f"{a['S'][1]:.4f}",
              "HS_Avg_F1": f"{a['HS'][0]:.4f}", "HS_SD": f"{a['HS'][1]:.4f}",
              "All3_Avg_F1": f"{a['A'][0]:.4f}", "All3_SD": f"{a['A'][1]:.4f}",
              "Human_Gain_pt": round((a['H'][0] - base['H'][0]) * 100, 2),
              "Swine_Gain_pt": round((a['S'][0] - base['S'][0]) * 100, 2),
              "HS_Gain_pt": round((a['HS'][0] - base['HS'][0]) * 100, 2),
              "All3_Gain_pt": round((a['A'][0] - base['A'][0]) * 100, 2)}
             for g, m, n, a in entries]
        ).to_csv(os.path.join(args.out, "final_summary.csv"), index=False,
                 encoding="utf-8-sig")

    # ---- performance-gap curve (macro-F1, 5-seed mean ± SD) ----
    banner("Performance-gap curve (macro-F1, 5-seed mean ± SD)")
    curve_rows = []
    for gap in all_gaps:
        sub = df[df["gap"] == gap]
        if sub.empty:
            continue
        row = [f"gap={gap}", sub["train_window"].iloc[0],
               int(sub["n_train"].iloc[0])]
        for model_name in models:
            g = sub[sub["model"] == model_name]
            row.append(ms(g["macro_F1"]) if not g.empty else "-")
        curve_rows.append(row)
    print_grid(["", "train window", "n_train"]
               + [MODEL_TITLES.get(m, m) for m in models], curve_rows)

    # ---- drop relative to the smallest gap ----
    gmin = min(all_gaps)
    banner(f"Drop relative to gap={gmin} (within the same model, pt)")
    drop_rows = []
    for model_name in models:
        gb = df[(df["gap"] == gmin) & (df["model"] == model_name)]["macro_F1"]
        if gb.empty:
            continue
        b = gb.mean()
        row = [MODEL_TITLES.get(model_name, model_name)]
        for gap in all_gaps:
            g = df[(df["gap"] == gap) & (df["model"] == model_name)]["macro_F1"]
            row.append(f"{(g.mean() - b) * 100:+.2f}" if not g.empty else "-")
        drop_rows.append(row)
    print_grid(["model"] + [f"gap={g}" for g in all_gaps], drop_rows)

    # ---- summary CSV + degradation rate ----
    summ = []
    for (gap, model_name), g in df.groupby(["gap", "model"]):
        summ.append({"gap": int(gap), "train_window": g["train_window"].iloc[0],
                     "n_train": int(g["n_train"].iloc[0]), "model": model_name,
                     "n_seeds": len(g),
                     "src_f1": round(g["src_f1"].mean(), 4),
                     "macro_P": round(g["macro_P"].mean(), 4),
                     "macro_R": round(g["macro_R"].mean(), 4),
                     "macro_F1": round(g["macro_F1"].mean(), 4),
                     "macro_F1_SD": round(g["macro_F1"].std(ddof=0), 4),
                     "Human_R": round(g["Human_R"].mean(), 4),
                     "Swine_P": round(g["Swine_P"].mean(), 4),
                     "worst_seed_F1": round(g["macro_F1"].min(), 4)})
    summ = pd.DataFrame(summ).sort_values(["model", "gap"])
    summ.to_csv(os.path.join(args.out, "gap_summary.csv"), index=False,
                encoding="utf-8-sig")
    summ.pivot(index="model", columns="gap", values="macro_F1").to_csv(
        os.path.join(args.out, "gap_curve.csv"), encoding="utf-8-sig")

    banner("Degradation rate (linear regression of macro-F1 on gap)")
    deg_rows = []
    for model_name in models:
        g = summ[summ["model"] == model_name].sort_values("gap")
        if len(g) < 2:
            continue
        x = g["gap"].to_numpy(dtype=float)
        y = g["macro_F1"].to_numpy(dtype=float)
        A = np.vstack([x, np.ones_like(x)]).T
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        pred = A @ coef
        r2 = (1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
              if y.std() > 0 else float("nan"))
        deg_rows.append([MODEL_TITLES.get(model_name, model_name),
                         f"{coef[0] * 100:+.2f}", f"{r2:.3f}",
                         f"{(y[0] - y[-1]) * 100:+.2f}",
                         f"{g['macro_F1_SD'].mean():.4f}",
                         f"{g['macro_F1'].min():.4f}"])
    print_grid(["model", "slope pt/year", "R²", f"drop gap{min(all_gaps)}→gap{max(all_gaps)}",
                "mean cross-seed SD", "worst setting"], deg_rows)

    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"gap_to_end": GAP_TO_END, "gaps_run": gaps,
                   "gaps_in_final_table": all_gaps,
                   "source_start": SOURCE_START,
                   "test_window": [TEST_START, TEST_END],
                   "seeds": seeds, "models": models, "epochs": args.epochs,
                   "batch_size": BATCH_SIZE, "lr": LR, "weight_decay": WEIGHT_DECAY,
                   "lmmd_weight": LMMD_WEIGHT, "lambda_gamma": LAMBDA_GAMMA,
                   "entropy_weight": ENTROPY_WEIGHT, "layer_weights": LAYER_WEIGHTS,
                   "note": "model.eval() runs before scoring a reused checkpoint, so the source "
                           "forward pass does not update the BatchNorm statistics"},
                  f, ensure_ascii=False, indent=2)
    log(f"\n[saved] {args.out}")
    log(f"elapsed {(time.time()-t_start)/60:.1f} min")
    banner("Done")


if __name__ == "__main__":
    main()
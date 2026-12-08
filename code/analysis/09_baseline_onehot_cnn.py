# -*- coding: utf-8 -*-
"""
A from-scratch one-hot encoded CNN baseline trained on raw amino-acid sequences,
evaluated on the 2022-2026 target window.

Protocol:
    Split source into train/val; select epoch on val.
    Refit on all 6801 source sequences; evaluate once on 12200 target sequences.
    Target labels are used only for the final evaluation.

    python 09_baseline_onehot_cnn.py --seeds 53 --epochs 2
"""

import argparse
import json
import os
import random
import time
import unicodedata

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader, TensorDataset

# Relocate the whole project by setting RPMASANLE_ROOT.
PROJ = os.environ.get("RPMASANLE_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.path.join(PROJ, "data")
OUT_ROOT = os.path.join(PROJ, "outputs")

CSV_FILE = os.path.join(DATA_ROOT, "final_sampled_data_GISAID.csv")
FEATURE_DIR = os.path.join(OUT_ROOT, "features_output_GISAID")
RESULT_DIR = os.path.join(OUT_ROOT, "cnn_panel")

LABELS = ["Human", "Swine", "Avian"]
NUM_CLASSES = 3
CLASS_LABELS = [0, 1, 2]

SOURCE_YEARS = (2009, 2021)
TARGET_YEARS = (2022, 2026)

SPLIT_SEED = 20240
VAL_FRACTION = 0.15

# 5 random seeds (same as 03_train_rpmasanle.py)
MODEL_SEEDS = [53, 554, 2026, 996, 127]

SIM_BANDS = [(0.90, 1.01), (0.80, 0.90), (0.0, 0.80)]

# Cross-comparison: RPMASANLE (5 checkpoints from 03_train_rpmasanle.py)
#  Its per-sample predictions are exported by the evaluation script with the same protocol;
#  this script only reads them.
RP_PRED_CSV = os.path.join(OUT_ROOT, "evaluation_results_gisaid", "predictions_per_sample.csv")
RP_CONFIG = "rpmasanle"
RP_NAME = "4. RPMASANLE (Full)"
CNN_NAME = "5. One-hot CNN (surface)"

MAX_LEN = 600
N_CHANNELS = 21          # 20 amino acids + 1 unknown residue
CNN_WIDTH = 128
DROPOUT = 0.3
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 60
USE_CLASS_WEIGHT = True
PREDICT_BATCH = 256

AA_VOCAB = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {a: i for i, a in enumerate(AA_VOCAB)}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def log(m=""):
    print(m, flush=True)

def banner(t, ch="=", w=96):
    log("\n" + ch * w)
    log(t)
    log(ch * w)

def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 2. Data
def load_raw(csv_file=CSV_FILE):
    if not os.path.exists(csv_file):
        raise FileNotFoundError(f"CSV file not found: {csv_file}")
    df = pd.read_csv(csv_file)
    need = {"accession", "sequence", "host", "subtype", "year", "domain"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    n0 = len(df)
    bad = (df["sequence"].isna() | (df["sequence"].astype(str).str.strip() == "")
           | ~df["year"].between(1900, 2100)
           | ~df["host"].astype(str).str.lower().isin(["human", "swine", "avian"]))
    if bad.any():
        log(f"[cleaning] Dropped {int(bad.sum())} invalid rows")
        df = df[~bad].copy()

    if "uid" in df.columns:
        df["_n"] = df["uid"].astype(str).str.extract(r"(\d+)$").astype(int)
        df = df.sort_values("_n", kind="stable").drop(columns=["_n"])
    df = df.reset_index(drop=True)
    df["label"] = df["host"].str.lower().map(
        {"human": 0, "swine": 1, "avian": 2})
    log(f"[data] {n0} -> {len(df)} rows")
    return df

def split_time(df):
    ts, te = SOURCE_YEARS
    qs, qe = TARGET_YEARS
    assert te < qs, "Training and test windows overlap"
    src = df[(df.year >= ts) & (df.year <= te)].reset_index(drop=True)
    tgt = df[(df.year >= qs) & (df.year <= qe)].reset_index(drop=True)
    assert set(src["domain"].unique()) == {"source"}, "Target samples found in the training window"
    assert set(tgt["domain"].unique()) == {"target"}, "Source samples found in the test window"
    for nm, d in (("source", src), ("target", tgt)):
        c = np.bincount(d["label"], minlength=NUM_CLASSES)
        log(f"[split] {nm}: n={len(d):5d} years {d.year.min()}-{d.year.max()} "
            f"H/S/A={c.tolist()} subtypes={d.subtype.nunique()}")
    return src, tgt

def make_train_val(y, val_fraction=VAL_FRACTION, seed=SPLIT_SEED):
    """Stratified split of source into train / val (disjoint and exhaustive)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for c in range(NUM_CLASSES):
        idx = np.nonzero(y == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_va = min(max(1, int(round(n * val_fraction))), max(0, n - 2))
        va.append(idx[:n_va])
        tr.append(idx[n_va:])
    tr = np.concatenate(tr) if tr else np.array([], dtype=int)
    va = np.concatenate(va) if va else np.array([], dtype=int)
    s_tr, s_va = set(tr.tolist()), set(va.tolist())
    assert s_tr.isdisjoint(s_va), "train/val overlap"
    assert len(s_tr) + len(s_va) == len(y), "train + val does not equal the full set"
    return tr, va

def assert_row_order(src_df, tgt_df):
    """Verify that the CSV row order matches the .pt row order."""
    s = torch.load(os.path.join(FEATURE_DIR, "source_features.pt"), map_location="cpu")
    t = torch.load(os.path.join(FEATURE_DIR, "target_features.pt"), map_location="cpu")
    ys, yt = s["labels"].long(), t["labels"].long()
    h2l = {"human": 0, "swine": 1, "avian": 2}
    y_src = torch.tensor(src_df.host.str.lower().map(h2l).to_numpy(), dtype=torch.long)
    y_tgt = torch.tensor(tgt_df.host.str.lower().map(h2l).to_numpy(), dtype=torch.long)
    assert len(ys) == len(src_df) and torch.equal(ys, y_src), "Source row order/labels do not match"
    assert len(yt) == len(tgt_df) and torch.equal(yt, y_tgt), "Target row order/labels do not match"
    log("[check] CSV and .pt row order/labels match")

# 3. Encoding and model
def encode_onehot(seqs, max_len=MAX_LEN, n_channels=N_CHANNELS):
    out = np.zeros((len(seqs), n_channels, max_len), dtype=np.float32)
    for i, s in enumerate(seqs):
        s = str(s).upper()[:max_len]
        L = len(s)
        if L == 0:
            continue
        idx = np.fromiter((AA_TO_IDX.get(c, -1) for c in s), dtype=np.int16, count=L)
        std = np.nonzero(idx >= 0)[0]
        if std.size:
            out[i, idx[std], std] = 1.0
        if n_channels >= 21:
            odd = np.nonzero(idx < 0)[0]
            if odd.size:
                out[i, 20, odd] = 1.0
    return out

class OneHotCNN(nn.Module):
    """Raw-sequence CNN: one-hot encoding + three Conv1d layers + global max pooling."""

    def __init__(self, in_channels=N_CHANNELS, max_len=MAX_LEN, width=CNN_WIDTH,
                 num_classes=NUM_CLASSES, dropout=DROPOUT):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels + 1, width, kernel_size=9, padding=4),
            nn.BatchNorm1d(width), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(width, width * 2, kernel_size=7, padding=3),
            nn.BatchNorm1d(width * 2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(width * 2, width * 2, kernel_size=5, padding=2),
            nn.BatchNorm1d(width * 2), nn.ReLU(), nn.AdaptiveMaxPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(width * 2, num_classes))

    def forward(self, x):
        valid = (x.sum(dim=1, keepdim=True) > 0).to(x.dtype)
        return self.classifier(self.features(torch.cat([x, valid], dim=1)))

@torch.no_grad()
def predict_proba(model, X, batch=PREDICT_BATCH):
    model = model.to(DEVICE).eval()
    X = torch.as_tensor(X)
    outs = []
    for i in range(0, X.shape[0], batch):
        outs.append(torch.softmax(model(X[i:i + batch].to(DEVICE)), 1).cpu().numpy())
    return np.concatenate(outs) if outs else np.zeros((0, NUM_CLASSES), np.float32)

# 4. Metrics
def macro_f1(y_true, y_pred):
    return float(f1_score(np.asarray(y_true), np.asarray(y_pred),
                          labels=CLASS_LABELS, average="macro", zero_division=0))

def evaluate(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(
        np.asarray(y_true), np.asarray(y_pred), labels=CLASS_LABELS,
        zero_division=0)
    return {"macro_F1": float(f.mean()), "macro_P": float(p.mean()),
            "macro_R": float(r.mean()),
            "acc": float(accuracy_score(y_true, y_pred)),
            "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
            "per_class_F1": [float(x) for x in f],
            "per_class_P": [float(x) for x in p],
            "per_class_R": [float(x) for x in r]}

def class_weights(y):
    c = np.bincount(np.asarray(y), minlength=NUM_CLASSES).astype(np.float64)
    c[c == 0] = 1.0
    return torch.as_tensor(c.sum() / (NUM_CLASSES * c), dtype=torch.float32,
                           device=DEVICE)

def make_source_loader(X, y, shuffle=True):
    ds = TensorDataset(torch.as_tensor(X), torch.as_tensor(np.asarray(y)))
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, drop_last=True)

# 5. Similarity
def nn_similarity(ref_df, query_df, chunk=512):
    from sklearn.feature_extraction.text import CountVectorizer

    def ng3(s):
        return [s[i:i + 3] for i in range(len(s) - 2)
                if not any(c in "X*-?BZUO" for c in s[i:i + 3])]

    vec = CountVectorizer(analyzer=ng3, binary=True, dtype=np.int64)
    B = vec.fit_transform(ref_df["sequence"].tolist())
    A = vec.transform(query_df["sequence"].tolist())
    sb = np.asarray(B.sum(axis=1)).ravel().astype(np.float32)
    sa = np.asarray(A.sum(axis=1)).ravel().astype(np.float32)
    best = np.zeros(A.shape[0], dtype=np.float32)
    for i in range(0, A.shape[0], chunk):
        inter = (A[i:i + chunk] @ B.T).toarray().astype(np.float32)
        union = sa[i:i + chunk, None] + sb[None, :] - inter
        best[i:i + chunk] = np.where(union > 0,
                                     inter / np.maximum(union, 1e-9), 0).max(axis=1)
    return best

def similarity_stratified(y_true, y_pred, sim, bands=SIM_BANDS, min_n=20):
    rows = []
    for lo, hi in bands:
        m = (sim >= lo) & (sim < hi)
        if m.sum() < min_n:
            continue
        ev = evaluate(np.asarray(y_true)[m], np.asarray(y_pred)[m])
        rows.append({"Similarity band": f"[{lo:.2f}, {min(hi,1.0):.2f}]",
                     "n": int(m.sum()),
                     "n_Human": int((np.asarray(y_true)[m] == 0).sum()),
                     "n_Swine": int((np.asarray(y_true)[m] == 1).sum()),
                     "n_Avian": int((np.asarray(y_true)[m] == 2).sum()),
                     "Human_F1": round(ev["per_class_F1"][0], 4),
                     "Swine_F1": round(ev["per_class_F1"][1], 4),
                     "Avian_F1": round(ev["per_class_F1"][2], 4),
                     "macro_F1": round(ev["macro_F1"], 4),
                     "acc": round(ev["acc"], 4)})
    return pd.DataFrame(rows)

# 5b. Comparison table (RPMASANLE vs one-hot CNN)
BAND_NAMES = ["[0.90, 1.00] (close relatives)",
              "[0.80, 0.90)",
              "[0.00, 0.80) (no close relatives)"]

DETAIL_HEADERS = ["", "Precision (Mean±SD)", "Recall (Mean±SD)",
                  "F1-score (Mean±SD)"]
MACRO_HEADERS = ["Config", "Precision (Mean±SD)", "Recall (Mean±SD)",
                 "F1-score (Mean±SD)"]
STRAT_HEADERS = ["Similarity band", "n", "Human F1", "Swine F1", "Avian F1",
                 "macro-F1", "acc"]

def _disp_w(s):
    """Display width: wide East Asian characters count as 2 columns so console tables align."""
    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1
               for c in str(s))

def print_grid(headers, rows, aligns=None):
    """Print a fixed-width table (first column left-aligned, others right-aligned)."""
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
    log(render(["-" * w[j] for j in range(len(headers))]))
    for r in rows:
        log(render(r))

def _ms(v):
    """Mean ± standard deviation (ddof=0)."""
    v = np.asarray(v, dtype=float)
    return f"{v.mean():.4f} ± {v.std(ddof=0):.4f}"

def detail_stats_rows(y_true, preds, labels=LABELS):
    """Table 1 rows: per-class Precision / Recall / F1 = Mean ± SD across seeds."""
    P, R, F = [], [], []
    for p in preds:
        pr, rc, f1, _ = precision_recall_fscore_support(
            np.asarray(y_true), np.asarray(p), labels=CLASS_LABELS,
            zero_division=0)
        P.append(pr)
        R.append(rc)
        F.append(f1)
    P, R, F = np.asarray(P), np.asarray(R), np.asarray(F)
    return [[labels[i], _ms(P[:, i]), _ms(R[:, i]), _ms(F[:, i])]
            for i in range(len(labels))]

def macro_summary_row(y_true, preds):
    """Macro P / R / F1 = Mean ± SD across seeds."""
    P, R, F = [], [], []
    for p in preds:
        pr, rc, f1, _ = precision_recall_fscore_support(
            np.asarray(y_true), np.asarray(p), labels=CLASS_LABELS,
            zero_division=0)
        P.append(pr.mean())
        R.append(rc.mean())
        F.append(f1.mean())
    return [_ms(P), _ms(R), _ms(F)]

def strat_rows(y_true, preds, sim, bands=SIM_BANDS, names=BAND_NAMES):
    """Table 2 rows: similarity band / n / per-class F1 / macro-F1 (Mean ± SD) / acc (Mean)."""
    y_true = np.asarray(y_true)
    out = []
    for k, (lo, hi) in enumerate(bands):
        m = (sim >= lo) & (sim < hi)
        if m.sum() == 0:
            continue
        P = np.asarray([precision_recall_fscore_support(
            y_true[m], np.asarray(p)[m], labels=CLASS_LABELS,
            zero_division=0)[2] for p in preds])
        f1 = [macro_f1(y_true[m], np.asarray(p)[m]) for p in preds]
        acc = [accuracy_score(y_true[m], np.asarray(p)[m]) for p in preds]
        out.append([names[k] if k < len(names) else f"[{lo:.2f}, {hi:.2f}]",
                    int(m.sum()),
                    f"{P[:, 0].mean():.4f}", f"{P[:, 1].mean():.4f}",
                    f"{P[:, 2].mean():.4f}", _ms(f1),
                    f"{np.mean(acc):.4f}"])
    return out

def preds_from_csv(pdf, seed, tgt_df, col="label_pred"):
    """Read one seed's predictions from the per-sample CSV and verify exact target row order."""
    sub = pdf[pdf.seed == seed]
    assert len(sub) == len(tgt_df), \
        f"seed={seed} has {len(sub)} prediction rows != target {len(tgt_df)}"
    if "accession" in sub.columns:
        assert (sub["accession"].to_numpy() ==
                tgt_df["accession"].to_numpy()).all(), \
            f"seed={seed} prediction row order does not match target"
    return sub[col].to_numpy().astype(int)

def load_rpmasanle_predictions(tgt_df, y_true, path=RP_PRED_CSV,
                               config=RP_CONFIG):
    """Read RPMASANLE per-sample predictions and align them to target row order by accession."""
    if not os.path.exists(path):
        log(f"\n[RPMASANLE] Prediction file not found; Table 1 [4.] and Table 2 item 2 will be skipped: {path}")
        return {}
    d = pd.read_csv(path)
    if "config" not in d.columns:
        log(f"[RPMASANLE] {path} has no config column; skipping")
        return {}
    d = d[d["config"].astype(str).str.lower() == str(config).lower()]
    if d.empty:
        log(f"[RPMASANLE] {path} has no records with config={config}; skipping")
        return {}

    out = {}
    for seed, sub in d.groupby("seed"):
        sub = sub.drop_duplicates(subset=["accession"], keep="first")
        al = sub.set_index("accession").reindex(tgt_df["accession"].to_numpy())
        assert al["label_pred"].notna().all(), \
            f"RPMASANLE seed={seed} has missing values after alignment"
        if "label_true" in al.columns:
            assert np.array_equal(al["label_true"].to_numpy().astype(int),
                                  np.asarray(y_true)), \
                f"RPMASANLE seed={seed} label order does not match this script's target"
        out[int(seed)] = al["label_pred"].to_numpy().astype(int)
    log(f"\n[RPMASANLE] Loaded {len(out)} seeds {sorted(out)}  <- {path}")
    return out

# 6. Training
def train_loop(model, X, y, n_epochs, crit=None, verbose=False, tag=""):
    crit = crit if crit is not None else nn.CrossEntropyLoss(
        weight=class_weights(y) if USE_CLASS_WEIGHT else None)
    loader = make_source_loader(X, y, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_epochs))
    for ep in range(n_epochs):
        model.train()
        for s_x, s_y in loader:
            s_x = torch.as_tensor(s_x).to(DEVICE)
            s_y = torch.as_tensor(s_y).to(DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(s_x), s_y)
            loss.backward()
            opt.step()
        sched.step()
        if verbose and (ep % 10 == 0 or ep == n_epochs - 1):
            log(f"    [{tag}] epoch {ep+1}/{n_epochs}")
    return model

def run_one_seed(seed, X_tr, y_tr, X_va, y_va, X_all, y_all, X_tgt, y_tgt,
                 epochs, verbose=True):
    """Train on train and select the epoch on val, retrain on all source, evaluate on target once."""
    # Epoch selection on the validation split.
    set_seed(seed)
    model = OneHotCNN().to(DEVICE)
    crit = nn.CrossEntropyLoss(weight=class_weights(y_tr)
                               if USE_CLASS_WEIGHT else None)
    loader = make_source_loader(X_tr, y_tr, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    best_f1, best_ep = -1.0, -1
    for ep in range(epochs):
        model.train()
        for s_x, s_y in loader:
            s_x = torch.as_tensor(s_x).to(DEVICE)
            s_y = torch.as_tensor(s_y).to(DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(s_x), s_y)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = model(torch.as_tensor(X_va).to(DEVICE)).argmax(1).cpu().numpy()
        f1_v = macro_f1(y_va, pv)
        if f1_v > best_f1:
            best_f1, best_ep = float(f1_v), ep
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            log(f"    [select] epoch {ep+1:3d} val_macroF1={f1_v:.4f} "
                f"best={best_f1:.4f}")

    refit_ep = max(1, best_ep + 1)

    # Refit on all source sequences for the selected number of epochs.
    set_seed(seed)
    model_B = OneHotCNN().to(DEVICE)
    assert len(X_all) == 6801, f"Full source should contain 6801 samples, got {len(X_all)}"
    crit_B = nn.CrossEntropyLoss(weight=class_weights(y_all)
                                 if USE_CLASS_WEIGHT else None)
    model_B = train_loop(model_B, X_all, y_all, refit_ep, crit_B, verbose,
                         f"refit/s{seed}")

    # Single evaluation pass on the target domain.
    proba = predict_proba(model_B, X_tgt)
    pred = proba.argmax(1)
    m = evaluate(y_tgt, pred)

    return {"best_val_f1": best_f1, "refit_epochs": refit_ep,
            "n_source_all": len(X_all), "metrics": m,
            "proba": proba, "pred": pred}

def main():
    ap = argparse.ArgumentParser(
        description="One-hot CNN static baseline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--csv", default=CSV_FILE)
    ap.add_argument("--out", default=RESULT_DIR)
    ap.add_argument("--seeds", default=",".join(str(s) for s in MODEL_SEEDS))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    os.makedirs(args.out, exist_ok=True)

    banner("One-hot CNN - surface-sequence baseline")
    log(f"Device {DEVICE} | seeds {len(seeds)} | epochs {args.epochs}")
    log(f"SPLIT_SEED = {SPLIT_SEED} | output {args.out}")

    df = load_raw(args.csv)
    src_df, tgt_df = split_time(df)
    assert_row_order(src_df, tgt_df)
    y_te = tgt_df["label"].to_numpy()

    # Train / val split
    random.seed(SPLIT_SEED)
    np.random.seed(SPLIT_SEED)
    tr, va = make_train_val(src_df["label"].to_numpy())
    log(f"\n[split] source-train {len(tr)} | source-val {len(va)} | "
        f"total {len(tr)+len(va)} | all source {len(src_df)}")
    assert len(tr) + len(va) == len(src_df)

    # Similarity to all source samples
    banner("Cross-window overlap check", ch="-")
    acc_i = len(set(src_df["accession"]) & set(tgt_df["accession"]))
    seq_i = len(set(src_df["sequence"]) & set(tgt_df["sequence"]))
    log(f"  accession intersection = {acc_i}")
    log(f"  identical-sequence intersection = {seq_i}")
    sim_full = nn_similarity(src_df, tgt_df)
    for thr in (0.99999, 0.99, 0.95, 0.90):
        cnt = int((sim_full >= thr).sum())
        log(f"  3-mer Jaccard >= {thr:<8}: {cnt:5d} ({cnt/len(tgt_df):6.2%})")
    log(f"  nearest-neighbor similarity p05={np.percentile(sim_full,5):.3f} "
        f"p50={np.percentile(sim_full,50):.3f} p95={np.percentile(sim_full,95):.3f}")

    log("\n[encoding] One-hot encoding in progress ...")
    t0 = time.time()
    X_tr = encode_onehot(src_df["sequence"].iloc[tr].tolist())
    X_va = encode_onehot(src_df["sequence"].iloc[va].tolist())
    X_all = encode_onehot(src_df["sequence"].tolist())        # all 6801
    X_te = encode_onehot(tgt_df["sequence"].tolist())
    log(f"[encoding] train {X_tr.shape} val {X_va.shape} all {X_all.shape} "
        f"tgt {X_te.shape} ({time.time()-t0:.1f}s)")

    y_tr = src_df["label"].to_numpy()[tr]
    y_va = src_df["label"].to_numpy()[va]
    y_all = src_df["label"].to_numpy()

    rows, pred_rows = [], []
    for si, seed in enumerate(seeds, 1):
        t0 = time.time()
        log(f"\n>> [{si}/{len(seeds)}] seed = {seed}")
        r = run_one_seed(seed, X_tr, y_tr, X_va, y_va, X_all, y_all, X_te, y_te,
                         args.epochs)
        m = r["metrics"]
        log(f"   Selected epoch = {r['refit_epochs']} | "
            f"full source retrain samples = {r['n_source_all']}")
        log(f"   Target macro-F1 = {m['macro_F1']:.4f} | "
            f"P={m['macro_P']:.4f} R={m['macro_R']:.4f} | "
            f"acc={m['acc']:.4f} bacc={m['balanced_acc']:.4f}")
        log(f"   Elapsed {time.time()-t0:.1f}s")

        row = {"config": "onehot_cnn", "seed": seed,
               "n_train": len(tr), "n_val": len(va),
               "n_refit_source": r["n_source_all"],
               "refit_epochs": r["refit_epochs"], "best_val_f1": r["best_val_f1"],
               "tgt_macro_F1": m["macro_F1"], "tgt_macro_P": m["macro_P"],
               "tgt_macro_R": m["macro_R"], "tgt_acc": m["acc"],
               "tgt_balanced_acc": m["balanced_acc"]}
        for i, lab in enumerate(LABELS):
            row[f"tgt_{lab}_P"] = m["per_class_P"][i]
            row[f"tgt_{lab}_R"] = m["per_class_R"][i]
            row[f"tgt_{lab}_F1"] = m["per_class_F1"][i]
        rows.append(row)

        for i in range(len(tgt_df)):
            pred_rows.append({
                "config": "onehot_cnn", "seed": seed,
                "accession": tgt_df["accession"].iloc[i],
                "year": int(tgt_df["year"].iloc[i]),
                "subtype": tgt_df["subtype"].iloc[i],
                "host_true": tgt_df["host"].iloc[i],
                "label_true": int(y_te[i]),
                "label_pred": int(r["pred"][i]),
                "p_Human": float(r["proba"][i][0]),
                "p_Swine": float(r["proba"][i][1]),
                "p_Avian": float(r["proba"][i][2]),
                "sim": float(sim_full[i])})

        if si % 5 == 0 or si == len(seeds):
            pd.DataFrame(rows).to_csv(
                os.path.join(args.out, "cnn_metrics_by_seed.csv"),
                index=False, encoding="utf-8-sig")
            pd.DataFrame(pred_rows).to_csv(
                os.path.join(args.out, "cnn_predictions_per_sample.csv"),
                index=False, encoding="utf-8-sig")

    mdf = pd.DataFrame(rows)
    pdf = pd.DataFrame(pred_rows)
    mdf.to_csv(os.path.join(args.out, "cnn_metrics_by_seed.csv"), index=False,
               encoding="utf-8-sig")
    pdf.to_csv(os.path.join(args.out, "cnn_predictions_per_sample.csv"),
               index=False, encoding="utf-8-sig")

    def ms(v):
        v = np.asarray(v, dtype=float)
        return f"{v.mean():.4f} ± {v.std(ddof=0):.4f}"

    # Summary
    banner(f"Summary ({len(mdf)} seeds, mean ± SD)", ch="-")
    log(f"  Target macro-F1     = {ms(mdf.tgt_macro_F1)}")
    log(f"  Target macro-P      = {ms(mdf.tgt_macro_P)}")
    log(f"  Target macro-R      = {ms(mdf.tgt_macro_R)}")
    log(f"  Target Accuracy     = {ms(mdf.tgt_acc)}")
    log(f"  Target BalancedAcc  = {ms(mdf.tgt_balanced_acc)}")
    log(f"  Worst / best seed   = {mdf.tgt_macro_F1.min():.4f} / "
        f"{mdf.tgt_macro_F1.max():.4f}")

    log("\n  Per-class P / R / F1:")
    for lab in LABELS:
        log(f"    {lab:<6} P={ms(mdf[f'tgt_{lab}_P'])}  "
            f"R={ms(mdf[f'tgt_{lab}_R'])}  F1={ms(mdf[f'tgt_{lab}_F1'])}")

    # Confusion matrix
    banner("Confusion matrix (average across seeds, rows=true, columns=predicted)", ch="-")
    cms = []
    for seed in seeds:
        sub = pdf[pdf.seed == seed]
        cms.append(confusion_matrix(sub.label_true, sub.label_pred,
                                    labels=CLASS_LABELS))
    cm = np.mean(cms, axis=0)
    log(pd.DataFrame(cm, index=[f"True {l}" for l in LABELS],
                     columns=[f"Pred {l}" for l in LABELS]).round(1).to_string())
    log("\n  Row-normalized:")
    log(pd.DataFrame(cm / cm.sum(axis=1, keepdims=True),
                     index=[f"True {l}" for l in LABELS],
                     columns=[f"Pred {l}" for l in LABELS]).round(4).to_string())

    # CNN's own similarity stratification (raw CSV retained)
    st_all = []
    for seed in seeds:
        sub = pdf[pdf.seed == seed]
        st = similarity_stratified(sub.label_true.to_numpy(),
                                   sub.label_pred.to_numpy(),
                                   sub.sim.to_numpy())
        st["seed"] = seed
        st_all.append(st)
    st_df = pd.concat(st_all, ignore_index=True)
    st_df.to_csv(os.path.join(args.out, "cnn_similarity_stratified.csv"),
                 index=False, encoding="utf-8-sig")

    # Retrieve per-seed predictions (and verify row order / similarity)
    preds_cnn = [preds_from_csv(pdf, s, tgt_df) for s in seeds]
    assert np.allclose(pdf[pdf.seed == seeds[0]]["sim"].to_numpy(), sim_full,
                       atol=1e-6), "sim in the per-sample CSV does not match the value recomputed by this script"

    # RPMASANLE per-sample predictions (read-only, no retraining)
    rp = load_rpmasanle_predictions(tgt_df, y_te)
    rp_order = [s for s in MODEL_SEEDS if s in rp] + \
               [s for s in sorted(rp) if s not in MODEL_SEEDS]
    preds_rp = [rp[s] for s in rp_order]
    if preds_rp and set(rp_order) != set(seeds):
        log(f"   CNN seeds {sorted(seeds)} != RPMASANLE seeds {sorted(rp_order)}; "
            f"the comparison below is for reference only")

    # Table 1: Detailed statistics - per-class Precision / Recall / F1-score = Mean ± SD over 5 runs
    banner("Table 1: Detailed statistics (5 independent runs, Mean ± SD)")
    detail_csv, macro_csv = [], []
    for name, ps, sd in ((RP_NAME, preds_rp, rp_order),
                         (CNN_NAME, preds_cnn, seeds)):
        if not ps:
            continue
        log("")
        log(f"Config: [{name}] detailed statistics (based on {len(sd)} independent runs)")
        rows_d = detail_stats_rows(y_te, ps)
        print_grid(DETAIL_HEADERS, rows_d)
        for r in rows_d:
            detail_csv.append({"Config": name, "Class": r[0],
                               "Precision (Mean±SD)": r[1],
                               "Recall (Mean±SD)": r[2],
                               "F1-score (Mean±SD)": r[3]})
        macro_csv.append([name] + macro_summary_row(y_te, ps))

    if macro_csv:
        log("\nmacro average (equal weight across 3 classes):")
        print_grid(MACRO_HEADERS, macro_csv)
        pd.DataFrame(detail_csv).to_csv(
            os.path.join(args.out, "panel_detail_stats.csv"), index=False,
            encoding="utf-8-sig")
        pd.DataFrame(macro_csv, columns=MACRO_HEADERS).to_csv(
            os.path.join(args.out, "panel_macro_stats.csv"), index=False,
            encoding="utf-8-sig")

    # Table 2: Similarity stratification - close relatives / 0.80-0.90 / no close relatives
    banner("Table 2: Stratified by nearest-neighbor 3-mer Jaccard similarity to source")
    n_hi = int((sim_full >= 0.90).sum())
    n_mid = int(((sim_full >= 0.80) & (sim_full < 0.90)).sum())
    n_lo = int((sim_full < 0.80).sum())
    log(f"  Sample counts by band: close relatives (>=0.90) {n_hi} | [0.80,0.90) {n_mid} | "
        f"no close relatives (<0.80) {n_lo} | total {n_hi + n_mid + n_lo}")

    strat_csv = []
    log("\n1) One-hot CNN")
    r_cnn = strat_rows(y_te, preds_cnn, sim_full)
    print_grid(STRAT_HEADERS, r_cnn)
    for row in r_cnn:
        strat_csv.append({"config": "onehot_cnn",
                          **dict(zip(STRAT_HEADERS, row))})
    if preds_rp:
        log("\n2) RPMASANLE")
        r_rp = strat_rows(y_te, preds_rp, sim_full)
        print_grid(STRAT_HEADERS, r_rp)
        for row in r_rp:
            strat_csv.append({"config": "rpmasanle",
                              **dict(zip(STRAT_HEADERS, row))})
    if strat_csv:
        pd.DataFrame(strat_csv).to_csv(
            os.path.join(args.out, "panel_similarity_stratified.csv"),
            index=False, encoding="utf-8-sig")

    # Required-condition check
    banner("Required-condition check", ch="-")
    ok = True
    for seed in seeds:
        sub = pdf[pdf.seed == seed]
        c1 = len(sub) == 12200
        c2 = sub["label_pred"].notna().all()
        c3 = mdf[mdf.seed == seed]["n_refit_source"].iloc[0] == 6801
        if not (c1 and c2 and c3):
            log(f"   seed={seed}: n={len(sub)} pred_valid={c2} src6801={c3}")
            ok = False
    log(f"  {len(seeds)} seeds: all prediction counts=12200, prediction column valid, retrain source=6801")
    log(f"  {' all passed' if ok else ' some checks failed'}")

    with open(os.path.join(args.out, "cnn_config.json"), "w", encoding="utf-8") as f:
        json.dump({"split_seed": SPLIT_SEED, "val_fraction": VAL_FRACTION,
                   "seeds": seeds, "n_seeds": len(seeds), "epochs": args.epochs,
                   "batch_size": BATCH_SIZE, "lr": LR,
                   "weight_decay": WEIGHT_DECAY, "max_len": MAX_LEN,
                   "channels": N_CHANNELS, "width": CNN_WIDTH,
                   "protocol": "train/val epoch selection -> retrain on all 6801 source samples -> "
                               "evaluate on target once",
                   "target_usage": "target is never touched during training or epoch selection"},
                  f, ensure_ascii=False, indent=2)
    log(f"\n[saved] {args.out}")
    banner("Done")

if __name__ == "__main__":
    main()
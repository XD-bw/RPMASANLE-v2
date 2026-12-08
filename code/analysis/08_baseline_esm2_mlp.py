# -*- coding: utf-8 -*-
"""
Three-group comparative evaluation: baseline / RPMASANLE / mlp_plain.
Output format matches 04_evaluate_target_domain.py.

Baseline and RPMASANLE load the weights trained by 03_train_rpmasanle.py and are
not retrained; mlp_plain has no counterpart there and is trained here with the
same protocol.

Trials follow the seed order of 04_evaluate_target_domain.py, seeds = [53, 554, 2026, 996, 127], i.e.
trial_0 <-> 53, trial_1 <-> 554, trial_2 <-> 2026, trial_3 <-> 996, trial_4 <-> 127.

Usage: python 08_baseline_esm2_mlp.py
optional: --epochs 100 / --seeds 53,554 / --skip-train / --force-train
"""

import argparse
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report

# 1. Paths and configuration

# Relocate the whole project by setting RPMASANLE_ROOT.
PROJ = os.environ.get("RPMASANLE_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.path.join(PROJ, "data")
OUT_ROOT = os.path.join(PROJ, "outputs")

CSV_FILE = os.path.join(DATA_ROOT, "final_sampled_data_GISAID.csv")

DATA_DIR = os.path.join(OUT_ROOT, "features_output_GISAID")
CKPT_DIR = os.path.join(OUT_ROOT, "checkpoints_gisaid")
RESULTS_DIR = os.path.join(OUT_ROOT, "evaluation_results_gisaid")

TARGET_FEATURES_FILE = os.path.join(DATA_DIR, "target_features.pt")
SOURCE_FEATURES_FILE = os.path.join(DATA_DIR, "source_features.pt")

# where the mlp_plain weights are saved (named like the other configurations)
MLP_CKPT_DIR = CKPT_DIR

TRIAL_METRICS_FILE = os.path.join(
    RESULTS_DIR,
    "three_group_trial_macro_metrics.csv",
)
SUMMARY_METRICS_FILE = os.path.join(
    RESULTS_DIR,
    "three_group_macro_summary.csv",
)

# seed order (identical to 03_train_rpmasanle.py)
SEEDS = [53, 554, 2026, 996, 127]


class CFG:
    MHA_HEADS = 4
    DROPOUT = 0.3
    BOTTLENECK_DIM = 256
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# mlp_plain training hyperparameters
MLP_HIDDEN = (512, 128)
BATCH_SIZE = 32
EPOCHS = 100
LR = 1e-4
WEIGHT_DECAY = 1e-2


def log(msg=""):
    print(msg, flush=True)


def banner(title, ch="=", w=100):
    log("\n" + ch * w)
    log(title)
    log(ch * w)


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# 2. Model architecture

class FinalMHANet(nn.Module):
    # must match 03_train_rpmasanle.py exactly
    def __init__(self, input_dim=1280, num_classes=3, use_residual=True):
        super().__init__()
        self.use_residual = use_residual

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
        )
        self.mha = nn.MultiheadAttention(
            embed_dim=512,
            num_heads=CFG.MHA_HEADS,
            batch_first=True,
            dropout=0.1,
        )
        self.bottleneck = nn.Sequential(
            nn.Linear(512, CFG.BOTTLENECK_DIM),
            nn.BatchNorm1d(CFG.BOTTLENECK_DIM),
            nn.ReLU(),
            nn.Dropout(CFG.DROPOUT),
        )
        self.classifier = nn.Linear(CFG.BOTTLENECK_DIM, num_classes)

    def forward(self, x):
        proj = self.input_proj(x)
        proj_sq = proj.unsqueeze(1)
        attn_out, _ = self.mha(proj_sq, proj_sq, proj_sq)
        f_attn = attn_out.squeeze(1)

        if self.use_residual:
            f_attn = f_attn + proj

        f2 = self.bottleneck(f_attn)
        out = self.classifier(f2)
        return f_attn, f2, out


class PlainMLP(nn.Module):
    """
    mlp_plain: a plain MLP with no MHA, no residual connection and no alignment.
    The return signature matches FinalMHANet (f_attn, f2, out), so the same
    evaluation code can be reused.
    """

    def __init__(self, input_dim=1280, hidden=MLP_HIDDEN, num_classes=3):
        super().__init__()
        layers, prev = [], input_dim
        for h in hidden:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(CFG.DROPOUT),
            ]
            prev = h
        layers += [nn.Linear(prev, num_classes)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        out = self.net(x)
        return None, None, out


# 3. Data loading (including the row-order contract check)

def load_features():
    if not os.path.exists(TARGET_FEATURES_FILE):
        raise FileNotFoundError(f"target-domain feature file not found: {TARGET_FEATURES_FILE}")

    log(f"-> loading target-domain test data: {TARGET_FEATURES_FILE}")
    target_pt = torch.load(TARGET_FEATURES_FILE, map_location="cpu")

    source_pt = None
    if os.path.exists(SOURCE_FEATURES_FILE):
        log(f"-> loading source-domain data: {SOURCE_FEATURES_FILE}")
        source_pt = torch.load(SOURCE_FEATURES_FILE, map_location="cpu")

    return source_pt, target_pt


def verify_row_order(source_pt, target_pt):
    """
    Verify that the CSV (restored to numeric uid order) and the .pt files agree
    on row count and, row by row, on labels.
    This is a precondition for loading the trained weights; on failure the script stops.
    """
    banner("Row-order contract check", ch="-")
    if not os.path.exists(CSV_FILE):
        log(f"  [skipped] CSV not found: {CSV_FILE}")
        return
    df = pd.read_csv(CSV_FILE)
    if "uid" in df.columns:
        df["_n"] = df["uid"].astype(str).str.extract(r"(\d+)$").astype(int)
        df = df.sort_values("_n", kind="stable").drop(columns=["_n"])
    df = df.reset_index(drop=True)
    h2l = {"human": 0, "swine": 1, "avian": 2}

    ok_all = True
    for name, pt in (("source", source_pt), ("target", target_pt)):
        if pt is None:
            continue
        dom = df[df["domain"] == name].reset_index(drop=True)
        y_csv = torch.tensor(dom["host"].str.lower().map(h2l).to_numpy(),
                             dtype=torch.long)
        y_pt = pt["labels"].long()
        n_ok = len(y_csv) == len(y_pt)
        y_ok = n_ok and torch.equal(y_csv, y_pt)
        ok_all = ok_all and n_ok and y_ok
        log(f"  {name}: CSV n={len(y_csv)} | PT n={len(y_pt)} | "
            f"row count match={n_ok} label match={y_ok}")
    if not ok_all:
        raise RuntimeError("the row-order contract does not hold; the trained weights would misalign rows, stopping.")
    log("   passed")


# 4. mlp_plain training

def train_mlp_plain(source_pt, seeds, epochs=EPOCHS, force=False):
    """
    Train mlp_plain with the base settings of the training script:
      - the whole source set is used for training, with no validation fold
      - after each epoch the weights are selected by F1 on the full source set and saved
      - AdamW(lr=1e-4, wd=1e-2) + CosineAnnealingLR
    Weights are saved as checkpoints_gisaid/trial_{i}_mlp_plain.pth.
    """
    if source_pt is None:
        raise FileNotFoundError("training mlp_plain requires source_features.pt")

    Xs = source_pt["features"].float()
    ys = source_pt["labels"].long()
    os.makedirs(MLP_CKPT_DIR, exist_ok=True)

    banner("Training mlp_plain", ch="-")
    log(f"  training set n={len(Xs)}  feature dim={Xs.shape[1]}  epochs={epochs}")
    log(f"  protocol: no validation fold, each epoch is selected by F1 on the full source set")

    for trial_idx, seed in enumerate(seeds):
        ckpt = os.path.join(MLP_CKPT_DIR, f"trial_{trial_idx}_mlp_plain.pth")
        if os.path.exists(ckpt) and not force:
            log(f"  [trial_{trial_idx} seed={seed}] weights already exist, skipping training: {ckpt}")
            continue

        set_seed(seed)
        model = PlainMLP(input_dim=Xs.shape[1]).to(CFG.DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        Xd = Xs.to(CFG.DEVICE)
        yd = ys.to(CFG.DEVICE)
        best_f1, best_ep = -1.0, -1
        from sklearn.metrics import f1_score as _f1

        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(Xs))
            for i in range(0, len(Xs), BATCH_SIZE):
                b = perm[i:i + BATCH_SIZE]
                if b.numel() < 2:
                    continue
                opt.zero_grad(set_to_none=True)
                _, _, out = model(Xd[b])
                F.cross_entropy(out, yd[b]).backward()
                opt.step()
            sched.step()

            # selection by F1 on the full source set
            model.eval()
            with torch.no_grad():
                _, _, out_s = model(Xd)
                pred_s = out_s.argmax(dim=1).cpu().numpy()
            f1 = _f1(ys.numpy(), pred_s, average="macro", zero_division=0)
            if f1 > best_f1:
                best_f1, best_ep = float(f1), ep
                torch.save(model.state_dict(), ckpt)

        log(f"  [trial_{trial_idx} seed={seed}] training done, "
            f"best_epoch={best_ep} source F1={best_f1:.4f} -> {ckpt}")


# 5. Evaluation functions

def evaluate_multi_trials_detailed(
    config_name,
    res_flag,
    target_data,
    num_trials=5,
):
    labels_map = ["Human", "Swine", "Avian"]
    all_reports = []

    trial_hs_avgs = []
    trial_all_avgs = []
    trial_macro_rows = []

    for trial_idx in range(num_trials):
        model_path = os.path.join(
            CKPT_DIR,
            f"trial_{trial_idx}_{config_name}.pth",
        )

        if not os.path.exists(model_path):
            log(f"[warning] model weights not found, skipping: {model_path}")
            continue

        # mlp_plain is not FinalMHANet, so the architecture is chosen by configuration name
        if config_name == "mlp_plain":
            model = PlainMLP(input_dim=target_data["features"].shape[1])
        else:
            model = FinalMHANet(use_residual=res_flag)
        model = model.to(CFG.DEVICE)
        model.load_state_dict(
            torch.load(model_path, map_location=CFG.DEVICE)
        )
        model.eval()

        with torch.no_grad():
            features = target_data["features"].to(CFG.DEVICE)
            y_true = target_data["labels"].long().cpu().numpy()
            _, _, output = model(features)
            y_pred = output.argmax(dim=1).cpu().numpy()

        # labels are fixed to 0, 1, 2 so that classes cannot shift when a trial never predicts one of them.
        report = classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=labels_map,
            output_dict=True,
            zero_division=0,
        )
        all_reports.append(report)

        human_f1 = report["Human"]["f1-score"]
        swine_f1 = report["Swine"]["f1-score"]

        trial_hs_avgs.append((human_f1 + swine_f1) / 2)
        trial_all_avgs.append(report["macro avg"]["f1-score"])

        trial_macro_rows.append({
            "Trial": trial_idx + 1,
            "Precision": report["macro avg"]["precision"],
            "Recall": report["macro avg"]["recall"],
            "F1 Score": report["macro avg"]["f1-score"],
        })

    valid_count = len(all_reports)
    if valid_count == 0:
        return None, 0, 0, "", 0, "", 0, [], None

    # per-host detail: mean ± SD over the five trials.
    stats = {}
    metric_keys = ["precision", "recall", "f1-score"]
    raw_f1_means = {}

    for label in labels_map:
        stats[label] = {}
        for metric_key in metric_keys:
            values = [report[label][metric_key] for report in all_reports]
            mean_value = np.mean(values)
            std_value = np.std(values, ddof=0)
            stats[label][metric_key] = f"{mean_value:.4f} ± {std_value:.4f}"

            if metric_key == "f1-score":
                raw_f1_means[label] = mean_value

    hs_avg_mean = np.mean(trial_hs_avgs)
    hs_avg_std = np.std(trial_hs_avgs, ddof=0)
    hs_avg_str = f"{hs_avg_mean:.4f} ± {hs_avg_std:.4f}"

    all_avg_mean = np.mean(trial_all_avgs)
    all_avg_std = np.std(trial_all_avgs, ddof=0)
    all_avg_str = f"{all_avg_mean:.4f} ± {all_avg_std:.4f}"

    df_detail = pd.DataFrame(stats).transpose()
    df_detail.columns = [
        "Precision (Mean±SD)",
        "Recall (Mean±SD)",
        "F1-score (Mean±SD)",
    ]

    macro_summary = {}
    for metric in ["Precision", "Recall", "F1 Score"]:
        values = [row[metric] for row in trial_macro_rows]
        macro_summary[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=0)),
        }

    return (
        df_detail,
        raw_f1_means["Human"],
        raw_f1_means["Swine"],
        hs_avg_str,
        hs_avg_mean,
        all_avg_str,
        all_avg_mean,
        trial_macro_rows,
        macro_summary,
    )



if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="three-group comparative evaluation: baseline / RPMASANLE / mlp_plain",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS),
                        help="seed list (the order defines the trial index)")
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help="number of mlp_plain training epochs")
    parser.add_argument("--skip-train", action="store_true",
                        help="skip mlp_plain training entirely and only evaluate existing weights")
    parser.add_argument("--force-train", action="store_true",
                        help="ignore existing weights and retrain mlp_plain")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    source_pt, target_pt = load_features()
    verify_row_order(source_pt, target_pt)

    # Train mlp_plain (the only group that needs training)
    if not args.skip_train:
        train_mlp_plain(source_pt, seeds, epochs=args.epochs,
                        force=args.force_train)

    experiments = [
        {
            "name": "baseline",
            "res": False,
            "desc": "1. Pure Baseline",
        },
        {
            "name": "RPMASANLE",
            "res": True,
            "desc": "2. RPMASANLE (Full)",
        },
        {
            "name": "mlp_plain",
            "res": False,
            "desc": "3. ESM-2 + MLP (no adaptation)",
        },
    ]

    summary_rows = []
    all_trial_macro_rows = []
    macro_summary_rows = []

    log("=" * 80)
    log("Running the final model evaluation (GISAID dataset | Mean ± SD)")
    log(f"seeds: {seeds}")
    log(f"baseline / RPMASANLE load the trained weights directly; mlp_plain is trained here")
    log("=" * 80)

    for experiment in experiments:
        result = evaluate_multi_trials_detailed(
            config_name=experiment["name"],
            res_flag=experiment["res"],
            target_data=target_pt,
            num_trials=len(seeds),
        )

        (
            df_detail,
            human_raw,
            swine_raw,
            hs_string,
            hs_raw,
            all_string,
            all_raw,
            trial_macro_rows,
            macro_summary,
        ) = result

        if df_detail is None:
            log(f"[warning] no usable model for {experiment['desc']}, skipping.")
            continue

        valid_count = len(trial_macro_rows)
        log(
            f"\n>> configuration: [{experiment['desc']}] "
            f"detailed statistics (based on {valid_count} independent runs)"
        )
        log("-" * 75)
        log(df_detail)
        log("-" * 75)

        summary_rows.append({
            "Config": experiment["desc"].split(". ")[1],
            "Human F1": df_detail.loc[
                "Human", "F1-score (Mean±SD)"
            ],
            "Swine F1": df_detail.loc[
                "Swine", "F1-score (Mean±SD)"
            ],
            "H&S Avg F1": hs_string,
            "All 3 Avg F1": all_string,
            "_raw_h": human_raw,
            "_raw_s": swine_raw,
            "_raw_hs": hs_raw,
            "_raw_all": all_raw,
        })

        for row in trial_macro_rows:
            all_trial_macro_rows.append({
                "Config Key": experiment["name"],
                "Config": experiment["desc"].split(". ")[1],
                **row,
            })

        macro_summary_rows.append({
            "Config Key": experiment["name"],
            "Config": experiment["desc"].split(". ")[1],
            "Valid Trials": valid_count,
            "Precision Mean": macro_summary["Precision"]["mean"],
            "Precision SD": macro_summary["Precision"]["std"],
            "Recall Mean": macro_summary["Recall"]["mean"],
            "Recall SD": macro_summary["Recall"]["std"],
            "F1 Mean": macro_summary["F1 Score"]["mean"],
            "F1 SD": macro_summary["F1 Score"]["std"],
        })

    # Composite gain table (relative to Pure Baseline)
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)

        baseline_rows = summary_df[
            summary_df["Config"] == "Pure Baseline"
        ]
        if baseline_rows.empty:
            raise RuntimeError("Pure Baseline not found; the gain cannot be computed.")

        baseline = baseline_rows.iloc[0]
        base_h = baseline["_raw_h"]
        base_s = baseline["_raw_s"]
        base_hs = baseline["_raw_hs"]
        base_all = baseline["_raw_all"]

        summary_df["Human Gain"] = summary_df["_raw_h"].apply(
            lambda value: f"{(value - base_h) * 100:+.2f}%"
        )
        summary_df["Swine Gain"] = summary_df["_raw_s"].apply(
            lambda value: f"{(value - base_s) * 100:+.2f}%"
        )
        summary_df["H&S Gain"] = summary_df["_raw_hs"].apply(
            lambda value: f"{(value - base_hs) * 100:+.2f}%"
        )
        summary_df["All 3 Gain"] = summary_df["_raw_all"].apply(
            lambda value: f"{(value - base_all) * 100:+.2f}%"
        )

        final_columns = [
            "Config",
            "Human F1",
            "Human Gain",
            "Swine F1",
            "Swine Gain",
            "H&S Avg F1",
            "H&S Gain",
            "All 3 Avg F1",
            "All 3 Gain",
        ]
        final_df = summary_df[final_columns]

        log("\n" + "=" * 100)
        log("FINAL SUMMARY: COMPOSITE GAIN ANALYSIS - GISAID")
        log("=" * 100)
        log(final_df.to_string(index=False))
        log("=" * 100)

    # Save per-trial data
    if all_trial_macro_rows:
        os.makedirs(RESULTS_DIR, exist_ok=True)

        trial_metrics_df = pd.DataFrame(all_trial_macro_rows)
        trial_metrics_df.to_csv(
            TRIAL_METRICS_FILE,
            index=False,
            encoding="utf-8-sig",
        )

        macro_summary_df = pd.DataFrame(macro_summary_rows)
        macro_summary_df.to_csv(
            SUMMARY_METRICS_FILE,
            index=False,
            encoding="utf-8-sig",
        )

        log(f"\nper-trial macro metrics saved: {TRIAL_METRICS_FILE}")
        log(f"three-configuration summary saved: {SUMMARY_METRICS_FILE}")
    else:
        log("no valid results, CSV not written.")
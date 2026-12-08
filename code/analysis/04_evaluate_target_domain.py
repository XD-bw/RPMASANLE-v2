import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report


# 1. Model architecture and configuration

# Relocate the whole project by setting RPMASANLE_ROOT.
PROJ = os.environ.get("RPMASANLE_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.path.join(PROJ, "data")
OUT_ROOT = os.path.join(PROJ, "outputs")

DATA_DIR = os.path.join(OUT_ROOT, "features_output_GISAID")
CKPT_DIR = os.path.join(OUT_ROOT, "checkpoints_gisaid")
RESULTS_DIR = os.path.join(OUT_ROOT, "evaluation_results_gisaid")

TARGET_FEATURES_FILE = os.path.join(DATA_DIR, "target_features.pt")
TRIAL_METRICS_FILE = os.path.join(
    RESULTS_DIR,
    "five_trial_macro_metrics.csv",
)
SUMMARY_METRICS_FILE = os.path.join(
    RESULTS_DIR,
    "five_trial_macro_summary.csv",
)


class CFG:
    MHA_HEADS = 4
    DROPOUT = 0.3
    BOTTLENECK_DIM = 256
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FinalMHANet(nn.Module):
    # Must match the training script exactly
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



def evaluate_multi_trials_detailed(
    config_name,
    res_flag,
    target_data,
    num_trials=5,
):
    labels_map = ["Human", "Swine", "Avian"]
    all_reports = []

    # Combined F1 metrics: the Human+Swine average and the all-three average.
    trial_hs_avgs = []
    trial_all_avgs = []

    # Per-trial Precision, Recall and F1 over the three hosts.
    # The plotting script reads these per-trial results directly.
    trial_macro_rows = []

    for trial_idx in range(num_trials):
        model_path = os.path.join(
            CKPT_DIR,
            f"trial_{trial_idx}_{config_name}.pth",
        )

        if not os.path.exists(model_path):
            print(f"[WARNING] Model checkpoint not found, skipped: {model_path}")
            continue

        model = FinalMHANet(use_residual=res_flag).to(CFG.DEVICE)
        model.load_state_dict(
            torch.load(model_path, map_location=CFG.DEVICE)
        )
        model.eval()

        with torch.no_grad():
            features = target_data["features"].to(CFG.DEVICE)
            y_true = target_data["labels"].long().cpu().numpy()
            _, _, output = model(features)
            y_pred = output.argmax(dim=1).cpu().numpy()

        # Fix labels to 0, 1 and 2 so that classes stay aligned when a trial never predicts one of them.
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
        avian_f1 = report["Avian"]["f1-score"]

        trial_hs_avgs.append((human_f1 + swine_f1) / 2)
        trial_all_avgs.append(report["macro avg"]["f1-score"])

        # The macro average over Human, Swine and Avian is computed inside each trial first.
        # The SD in the second script is therefore the SD across the 5 trials.
        trial_macro_rows.append({
            "Trial": trial_idx + 1,
            "Precision": report["macro avg"]["precision"],
            "Recall": report["macro avg"]["recall"],
            "F1 Score": report["macro avg"]["f1-score"],
        })

    valid_count = len(all_reports)
    if valid_count == 0:
        return None, 0, 0, "", 0, "", 0, [], None

    # Per-host detailed metrics: mean ± SD over the five trials.
    stats = {}
    metric_keys = ["precision", "recall", "f1-score"]
    raw_f1_means = {}

    for label in labels_map:
        stats[label] = {}
        for metric_key in metric_keys:
            values = [
                report[label][metric_key]
                for report in all_reports
            ]
            mean_value = np.mean(values)
            std_value = np.std(values, ddof=0)
            stats[label][metric_key] = (
                f"{mean_value:.4f} ± {std_value:.4f}"
            )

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

    # Combined metric mean ± SD across the five trials.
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
    if not os.path.exists(TARGET_FEATURES_FILE):
        raise FileNotFoundError(
            f"Target-domain feature file not found: {TARGET_FEATURES_FILE}"
        )

    print(f"-> Loading target-domain test data: {TARGET_FEATURES_FILE}")
    target_pt = torch.load(TARGET_FEATURES_FILE, map_location="cpu")

    experiments = [
        {
            "name": "baseline",
            "res": False,
            "desc": "1. Pure Baseline",
        },
        {
            "name": "residual_only",
            "res": True,
            "desc": "2. Residual Only",
        },
        {
            "name": "LMMD_only",
            "res": False,
            "desc": "3. LMMD Only",
        },
        {
            "name": "RPMASANLE",
            "res": True,
            "desc": "4. RPMASANLE (Full)",
        },
    ]

    summary_rows = []
    all_trial_macro_rows = []
    macro_summary_rows = []

    print("=" * 80)
    print("Running the final model evaluation (GISAID dataset | Mean ± SD)")
    print("=" * 80)

    for experiment in experiments:
        result = evaluate_multi_trials_detailed(
            config_name=experiment["name"],
            res_flag=experiment["res"],
            target_data=target_pt,
            num_trials=5,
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
            print(f"[WARNING] {experiment['desc']} has no available model, skipped.")
            continue

        valid_count = len(trial_macro_rows)
        print(
            f"\n>> Experiment config: [{experiment['desc']}] "
            f"Detailed statistics (based on {valid_count} independent runs)"
        )
        print("-" * 75)
        print(df_detail)
        print("-" * 75)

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

    # Composite gain table relative to the baseline.
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)

        baseline_rows = summary_df[
            summary_df["Config"] == "Pure Baseline"
        ]
        if baseline_rows.empty:
            raise RuntimeError("Pure Baseline not found; cannot compute the gains.")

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

        print("\n" + "=" * 100)
        print("FINAL SUMMARY: COMPOSITE GAIN ANALYSIS - GISAID")
        print("=" * 100)
        print(final_df.to_string(index=False))
        print("=" * 100)

    # Per-trial data written for the plotting script.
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

        print(f"\nPer-trial composite metrics saved to: {TRIAL_METRICS_FILE}")
        print(f"Five-trial summary saved to: {SUMMARY_METRICS_FILE}")
    else:
        print("No valid results; no CSV files were generated.")

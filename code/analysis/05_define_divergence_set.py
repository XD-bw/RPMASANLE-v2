import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os

# GISAID root directory
# Relocate the whole project by setting RPMASANLE_ROOT.
PROJ = os.environ.get("RPMASANLE_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.path.join(PROJ, "data")
OUT_ROOT = os.path.join(PROJ, "outputs")

GISAID_ROOT = OUT_ROOT

DATA_DIR = os.path.join(GISAID_ROOT, "features_output_GISAID")
CKPT_DIR = os.path.join(GISAID_ROOT, "checkpoints_gisaid")

TARGET_FEATURES_FILE = os.path.join(DATA_DIR, 'target_features.pt')

# Recovered virus list, stored under the GISAID root
OUTPUT_FILE = os.path.join(GISAID_ROOT, "CONSENSUS_RECOVERED_VIRUSES_GISAID.csv")

#  Cleaned GISAID CSV, used to recover the accession and the sequence information
CSV_PATH = os.path.join(DATA_ROOT, "final_sampled_data_GISAID.csv")


class CFG:
    MHA_HEADS = 4
    DROPOUT = 0.3
    BOTTLENECK_DIM = 256
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 1. Model architecture
class FinalMHANet(nn.Module):
    def __init__(self, input_dim=1280, num_classes=3, use_residual=True):
        super(FinalMHANet, self).__init__()
        self.use_residual = use_residual
        self.input_proj = nn.Sequential(nn.Linear(input_dim, 512), nn.LayerNorm(512), nn.ReLU())
        self.mha = nn.MultiheadAttention(embed_dim=512, num_heads=CFG.MHA_HEADS, batch_first=True, dropout=0.1)
        self.bottleneck = nn.Sequential(
            nn.Linear(512, CFG.BOTTLENECK_DIM),
            nn.BatchNorm1d(CFG.BOTTLENECK_DIM),
            nn.ReLU(),
            nn.Dropout(CFG.DROPOUT)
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


# 2. Core analysis logic
def consensus_analysis():
    if not os.path.exists(TARGET_FEATURES_FILE):
        print(f"[Error] Target-domain feature file not found: {TARGET_FEATURES_FILE}")
        return

    print(f"-> Loading the target-domain test data: {TARGET_FEATURES_FILE}")
    t_pt = torch.load(TARGET_FEATURES_FILE)
    features = t_pt['features'].to(CFG.DEVICE)
    labels = t_pt['labels'].long().cpu().numpy()

    if not os.path.exists(CSV_PATH):
        print(f"[Error] Raw cleaned data file not found: {CSV_PATH} (used to trace back sequence information)")
        print(f"Set CSV_PATH to the cleaned GISAID CSV.")
        return

    df_all = pd.read_csv(CSV_PATH)
    df_target = df_all[df_all['domain'] == 'target'].reset_index(drop=True)

    num_samples = len(labels)
    num_trials = 5

    # Class indices
    HUMAN_LABEL = 0
    SWINE_LABEL = 1
    AVIAN_LABEL = 2

    # Initialize the matrices that record how each virus behaves over the 5 trials
    baseline_wrong_matrix = np.zeros((num_samples, num_trials))
    rpm_right_matrix = np.zeros((num_samples, num_trials))

    # Matrices that record Baseline errors assigned to swine or avian
    baseline_pred_swine_matrix = np.zeros((num_samples, num_trials))
    baseline_pred_avian_matrix = np.zeros((num_samples, num_trials))

    print(f"\n{'=' * 30} Starting consistency analysis over 5 trials ({num_samples} samples in total) {'=' * 30}")

    for i in range(num_trials):
        b_path = os.path.join(CKPT_DIR, f"trial_{i}_baseline.pth")
        f_path = os.path.join(CKPT_DIR, f"trial_{i}_RPMASANLE.pth")

        if not os.path.exists(b_path) or not os.path.exists(f_path):
            print(f"[Warning] Model files for trial {i} are missing; this trial is skipped")
            continue

        # Baseline model
        model_b = FinalMHANet(use_residual=False).to(CFG.DEVICE)
        model_b.load_state_dict(torch.load(b_path, map_location=CFG.DEVICE))
        model_b.eval()

        # RPMASANLE model
        model_f = FinalMHANet(use_residual=True).to(CFG.DEVICE)
        model_f.load_state_dict(torch.load(f_path, map_location=CFG.DEVICE))
        model_f.eval()

        with torch.no_grad():
            _, _, out_b = model_b(features)
            preds_b = out_b.max(1)[1].cpu().numpy()

            _, _, out_f = model_f(features)
            preds_f = out_f.max(1)[1].cpu().numpy()

            # Flag Baseline errors on human samples
            baseline_wrong_matrix[:, i] = (labels == HUMAN_LABEL) & (preds_b != HUMAN_LABEL)

            # Record the class the error was assigned to
            baseline_pred_swine_matrix[:, i] = (labels == HUMAN_LABEL) & (preds_b == SWINE_LABEL)
            baseline_pred_avian_matrix[:, i] = (labels == HUMAN_LABEL) & (preds_b == AVIAN_LABEL)

            # Flag correct RPMASANLE predictions
            rpm_right_matrix[:, i] = (labels == HUMAN_LABEL) & (preds_f == HUMAN_LABEL)

    # Compute the summary statistics
    missed_count = np.sum(baseline_wrong_matrix, axis=1)
    rescued_count = np.sum(rpm_right_matrix, axis=1)

    # Selection rule: Baseline misses >= 3 and RPMASANLE rescues >= 3
    criteria = (labels == HUMAN_LABEL) & (missed_count >= 3) & (rescued_count >= 3)
    indices = np.where(criteria)[0]

    if len(indices) > 0:
        result_df = df_target.iloc[indices].copy()
        result_df['baseline_missed_frequency'] = missed_count[indices].astype(int)
        result_df['rpm_rescue_frequency'] = rescued_count[indices].astype(int)

        # Save to the GISAID root directory
        result_df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')

        print("\n" + "=" * 70)
        print(f"Consistency analysis complete")
        print(f" > Human samples in total: {np.sum(labels == HUMAN_LABEL)}")
        print(f" > Persistently misclassified and rescued viruses (Missed>=3 & Rescued>=3): {len(result_df)}")
        print(f" > Dedicated list saved to: {OUTPUT_FILE}")

        # Distribution of the misclassification directions (console only)
        swine_misses_total = np.sum(baseline_pred_swine_matrix[indices])
        avian_misses_total = np.sum(baseline_pred_avian_matrix[indices])
        total_misses = swine_misses_total + avian_misses_total

        swine_dominant_count = np.sum(
            np.sum(baseline_pred_swine_matrix[indices], axis=1) > np.sum(baseline_pred_avian_matrix[indices], axis=1))
        avian_dominant_count = np.sum(
            np.sum(baseline_pred_avian_matrix[indices], axis=1) > np.sum(baseline_pred_swine_matrix[indices], axis=1))

        print("\n" + "=" * 35)
        print("Baseline misclassification directions (rescued persistent strains only)")
        if total_misses > 0:
            print(f" -> Across the {len(result_df)} viruses and {int(total_misses)} total misses:")
            print(f"    * Times assigned to swine: {int(swine_misses_total)} ({swine_misses_total / total_misses:.1%})")
            print(f"    * Times assigned to avian: {int(avian_misses_total)} ({avian_misses_total / total_misses:.1%})")

            print(f"\n -> Per-virus breakdown:")
            print(f"    * Viruses more often misclassified as swine: {swine_dominant_count}")
            print(f"    * Viruses more often misclassified as avian: {avian_dominant_count}")
        print("=" * 35)

        print("\nExample viruses (sorted by rescue frequency):")
        pd.set_option('display.width', 1000)
        print(result_df[['accession', 'subtype', 'baseline_missed_frequency', 'rpm_rescue_frequency']].sort_values(
            by='baseline_missed_frequency', ascending=False).head(10))
        print("=" * 70)
    else:
        print("\n[Info] No sample met the frequency thresholds in all 5 trials.")


if __name__ == "__main__":
    consensus_analysis()
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
import os
import math
from Bio import Align
from tqdm import tqdm
import warnings

# Silence the warnings
warnings.filterwarnings("ignore")

# GISAID root directory
# Relocate the whole project by setting RPMASANLE_ROOT.
PROJ = os.environ.get("RPMASANLE_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.path.join(PROJ, "data")
OUT_ROOT = os.path.join(PROJ, "outputs")

GISAID_ROOT = OUT_ROOT

# 1. Virus list of the divergence set (input file 1)
CONSENSUS_FILE = os.path.join(GISAID_ROOT, "CONSENSUS_RECOVERED_VIRUSES_GISAID.csv")

# 2. Raw GISAID data (input file 2)
RAW_DATA_FILE = os.path.join(DATA_ROOT, "final_sampled_data_GISAID.csv")

# 3. Directory of the per-site results
RESULTS_DIR = os.path.join(GISAID_ROOT, "microscopic_results")


class CFG:
    MIN_SEQ_LENGTH = 400
    MAX_SEQ_LENGTH = 600
    #  Only the calibrated H1N1 data is used
    SUBTYPES_TO_ANALYZE = ['H1N1']


# 1. Journal-style plotting configuration
def set_sci_style():
    """Set the journal figure style."""
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
    plt.rcParams['font.size'] = 14
    plt.rcParams['axes.linewidth'] = 1.5
    plt.rcParams['xtick.major.width'] = 1.5
    plt.rcParams['ytick.major.width'] = 1.5
    plt.rcParams['xtick.direction'] = 'out'
    plt.rcParams['ytick.direction'] = 'out'
    plt.rcParams['svg.fonttype'] = 'none'
    plt.rcParams['figure.autolayout'] = False


set_sci_style()

# 2. Global constants and color palette
AA_PALETTE = {
    'A': '#C8C8C8', 'G': '#EBEBEB', 'I': '#0F820F', 'L': '#0F820F',
    'P': '#DC9682', 'V': '#0F820F', 'M': '#E6E600',
    'F': '#3232AA', 'W': '#B45AB4', 'Y': '#3232AA',
    'N': '#00DCDC', 'C': '#E6E600', 'Q': '#00DCDC', 'S': '#FA9600', 'T': '#FA9600',
    'R': '#145AFF', 'H': '#8282D2', 'K': '#145AFF',
    'D': '#E60A0A', 'E': '#E60A0A',
    '-': '#FFFFFF', 'X': '#333333'
}


# 3. Core alignment logic (CA07 is always used)
def perform_reference_guided_alignment(ref_seq, query_seqs, group_name="Unknown"):
    """
    All alignments must be based on the input ref_seq (CA07 is always passed here).
    """
    aligner = Align.PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -2
    aligner.extend_gap_score = -0.5

    aligned_results = []

    for seq in tqdm(query_seqs, desc=f" > Aligning {group_name}", unit="seq", leave=False):
        clean_seq = seq.upper().replace('J', 'X').replace('B', 'X').replace('Z', 'X')
        try:
            alignment = aligner.align(ref_seq, clean_seq)[0]
            aligned_ref = alignment[0]
            aligned_query = alignment[1]

            final_mapped_seq = []
            for char_ref, char_query in zip(aligned_ref, aligned_query):
                if char_ref != '-':
                    final_mapped_seq.append(char_query)
            aligned_results.append("".join(final_mapped_seq))
        except Exception:
            aligned_results.append('-' * len(ref_seq))

    return aligned_results


# 4. Main plotting routine
def plot_subtype_sci_analysis(subtype):
    st_dir = os.path.join(RESULTS_DIR, subtype)
    #  Read the lab-verified fingerprint table
    mutation_file = os.path.join(st_dir, f'{subtype}_LAB_VERIFIED_MUTATION_FINGERPRINT.csv')

    if not os.path.exists(mutation_file):
        print(f" [Info] Skipping {subtype}: fingerprint analysis result file not found ({mutation_file}).")
        return

    print(f"\n>> Plotting the cross-host convergent evolution profile for subtype [{subtype}]...")
    print("-" * 75)

    df_mutations = pd.read_csv(mutation_file)
    if df_mutations.empty:
        print(f" [Info] The feature list of {subtype} is empty; plotting is skipped.")
        return

    df_all = pd.read_csv(RAW_DATA_FILE)
    df_recovered = pd.read_csv(CONSENSUS_FILE)

    raw_source_human = \
    df_all[(df_all['domain'] == 'source') & (df_all['host'] == 'human') & (df_all['subtype'] == subtype)][
        'sequence'].tolist()
    raw_misclassified = df_recovered[df_recovered['subtype'] == subtype]['sequence'].tolist()
    raw_source_swine = \
    df_all[(df_all['domain'] == 'source') & (df_all['host'] == 'swine') & (df_all['subtype'] == subtype)][
        'sequence'].tolist()

    source_human_seqs = [s for s in raw_source_human if len(s) >= CFG.MIN_SEQ_LENGTH]
    misclassified_seqs = [s for s in raw_misclassified if len(s) >= CFG.MIN_SEQ_LENGTH]
    source_swine_seqs = [s for s in raw_source_swine if len(s) >= CFG.MIN_SEQ_LENGTH]

    if not source_human_seqs or not misclassified_seqs or not source_swine_seqs:
        print(f" [Warning] One of the sequence groups of {subtype} is too small; the figure cannot be drawn.")
        return

    #  CA07 is always used as the reference
    vip_row = df_all[df_all['accession'] == 'VIP_A_California_07_2009']
    if not vip_row.empty:
        reference_seq = vip_row['sequence'].values[0]
        print(f" > [Calibration] The VIP strain A/California/07/2009 is mounted, so the plot coordinates stay aligned.")
    else:
        print(" > [Fatal] VIP CA07 was not found; the figure cannot be drawn.")
        return

    print(f" > Building a unified coordinate system (Ref-Guided Alignment)...")
    aligned_source_human = perform_reference_guided_alignment(reference_seq, source_human_seqs, "Source-Human")
    aligned_misclassified = perform_reference_guided_alignment(reference_seq, misclassified_seqs,
                                                               "Target-Misclassified")
    aligned_source_swine = perform_reference_guided_alignment(reference_seq, source_swine_seqs, "Source-Swine")

    groups = [aligned_source_human, aligned_misclassified, aligned_source_swine]
    group_labels = ['Human\n(Source)', 'Misclassified\n(Target)', 'Swine\n(Source)']

    num_sites = len(df_mutations)
    cols = 5
    rows = math.ceil(num_sites / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(18, 4.0 * rows), constrained_layout=True)
    if num_sites == 1: axes = np.array([axes])
    axes_flat = axes.flatten()

    print(f" > Rendering the bar charts of {num_sites} calibrated mutation sites...")

    #  Iterate over the fingerprint table: site index from Raw_Index, title from Domain_Position
    for i, row in df_mutations.iterrows():
        ax = axes_flat[i]

        raw_idx = int(row['Raw_Index'])
        domain_pos = row['Domain_Position']  # e.g. HA1_275
        ref_aa = row['CA07_Ref_AA']

        pos = raw_idx - 1  # convert to a 0-based index for Python string slicing

        for g_idx, seq_list in enumerate(groups):
            if not seq_list: continue

            valid_chars = [s[pos] for s in seq_list if s[pos] not in ['X', '?', '*']]
            counts = Counter(valid_chars)
            total = sum(counts.values())
            if total == 0: continue

            sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)

            bottom = 0
            for aa, count in sorted_counts:
                freq = count / total
                color = AA_PALETTE.get(aa, '#999999')
                hatch = '///' if aa == '-' else None

                ax.bar(g_idx, freq, bottom=bottom, width=0.7, color=color, edgecolor='black', linewidth=0.8,
                       hatch=hatch)

                if freq > 0.05:
                    label_text = "Del" if aa == '-' else aa
                    ax.text(g_idx, bottom + freq / 2, label_text, ha='center', va='center', color='black', fontsize=15,
                            fontweight='bold', zorder=10)
                bottom += freq

        # Subplot styling
        #  Titles use HA1_XX numbering
        ax.set_title(f'{domain_pos}\n(CA07_Ref: {ref_aa})', fontsize=16, fontweight='bold', pad=10)
        ax.set_ylim(0, 1.05)

        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(group_labels, fontsize=12, rotation=0)

        ax.yaxis.grid(True, linestyle='--', which='major', color='grey', alpha=0.3)
        ax.set_axisbelow(True)

        if i % cols == 0:
            ax.set_ylabel('Frequency', fontsize=14, fontweight='bold')
        else:
            ax.set_yticklabels([])
            ax.set_ylabel('')

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # Remove the unused empty subplots
    for j in range(num_sites, len(axes_flat)):
        fig.delaxes(axes_flat[j])

    plt.suptitle(f'{subtype} Evolutionary Drift Profile: Human to Swine-like Signatures', fontsize=22,
                 fontweight='bold', y=1.02)

    out_pdf = os.path.join(st_dir, f'{subtype}_SCI_Profile.pdf')
    out_png = os.path.join(st_dir, f'{subtype}_SCI_Profile.png')

    plt.savefig(out_pdf, dpi=600, bbox_inches='tight', format='pdf')
    plt.savefig(out_png, dpi=300, bbox_inches='tight')

    print(f" [OK] The cross-host convergent evolution profile was rendered and exported.")
    print(f"   > Vector figure (PDF): {out_pdf}")
    print(f"   > Preview figure (PNG): {out_png}")


if __name__ == "__main__":
    if not os.path.exists(CONSENSUS_FILE):
        print(f"\n[Error] '{CONSENSUS_FILE}' is missing from the current directory.")
    elif not os.path.exists(RAW_DATA_FILE):
        print(f"\n[Error] The raw data file '{RAW_DATA_FILE}' is missing.")
    else:
        print(f"\n{'=' * 30} Running the evolutionary fingerprint visualization {'=' * 30}")
        for st in CFG.SUBTYPES_TO_ANALYZE:
            plot_subtype_sci_analysis(st)

        print("\n" + "=" * 70)
        print("All subtype visualization tasks are complete")
        print("=" * 70)
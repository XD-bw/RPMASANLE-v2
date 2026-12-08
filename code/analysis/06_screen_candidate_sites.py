import pandas as pd
import numpy as np
from collections import Counter
import os
from tqdm import tqdm
from Bio import Align
import warnings

# Silence the Biopython warnings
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

# 3. Output directory of the per-site feature tables
RESULTS_DIR = os.path.join(GISAID_ROOT, "microscopic_results")


class CFG:
    MIN_SEQ_LENGTH = 400
    MAX_SEQ_LENGTH = 600
    #  Only the H1N1 target is mapped
    SUBTYPES_TO_ANALYZE = ['H1N1']


# 1. Core sequence processing and alignment functions
def perform_reference_guided_alignment(ref_seq, query_seqs):
    """
    Align all query sequences to the coordinate system of the reference (CA07).
    Strategy: map-to-reference (insertions relative to the reference are dropped,
    deletions relative to the reference are kept).
    """
    aligner = Align.PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -2
    aligner.extend_gap_score = -0.5

    aligned_results = []

    for seq in tqdm(query_seqs, desc=" > Aligning", unit="seq", leave=False):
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


def get_valid_aa_counts(seq_list, idx):
    noise_chars = ['X', '?', '*', '.']
    aas = [s[idx] for s in seq_list if s[idx] not in noise_chars]

    if not aas:
        return None, 0, Counter()

    counts = Counter(aas)
    total = sum(counts.values())
    top_aa, top_count = counts.most_common(1)[0]
    return top_aa, top_count / total, counts


# 2. Main per-site fingerprint analysis
def microscopic_feature_analysis():
    if not os.path.exists(CONSENSUS_FILE) or not os.path.exists(RAW_DATA_FILE):
        print("[Error] Input files not found; check the paths.")
        return

    os.makedirs(RESULTS_DIR, exist_ok=True)
    df_all = pd.read_csv(RAW_DATA_FILE)
    df_recovered = pd.read_csv(CONSENSUS_FILE)

    print(f"\n{'=' * 40}\nRunning the microscopic mutation fingerprint analysis (H1N1 absolute calibration)\n{'=' * 40}")

    for st in CFG.SUBTYPES_TO_ANALYZE:
        st_dir = os.path.join(RESULTS_DIR, st)
        os.makedirs(st_dir, exist_ok=True)

        print(f"\n>> Analyzing subtype: [{st}]")
        print("-" * 75)

        raw_source = df_all[(df_all['domain'] == 'source') & (df_all['host'] == 'human') & (df_all['subtype'] == st)][
            'sequence'].tolist()
        raw_recovered = df_recovered[df_recovered['subtype'] == st]['sequence'].tolist()

        source_seqs = [s for s in raw_source if len(s) >= CFG.MIN_SEQ_LENGTH]
        recovered_seqs = [s for s in raw_recovered if len(s) >= CFG.MIN_SEQ_LENGTH]

        print(f" > Sample filtering: Source {len(raw_source)} -> {len(source_seqs)} sequences")
        print(f" > Sample filtering: Recovered {len(raw_recovered)} -> {len(recovered_seqs)} sequences")

        #  Core logic: CA07 is always used as the reference coordinate system
        vip_row = df_all[df_all['accession'] == 'VIP_A_California_07_2009']
        if not vip_row.empty:
            reference_seq = vip_row['sequence'].values[0]
            print(f" > [OK] The VIP strain A/California/07/2009 is locked as the absolute coordinate reference. Length: {len(reference_seq)} AA")
        else:
            print(" > [Fatal] The VIP CA07 strain is missing from the dataset.")
            return

        print(f" > Aligning the Source group ({len(source_seqs)} sequences)...")
        aligned_source = perform_reference_guided_alignment(reference_seq, source_seqs)

        print(f" > Aligning the Recovered group ({len(recovered_seqs)} sequences)...")
        aligned_recovered = perform_reference_guided_alignment(reference_seq, recovered_seqs)

        print(f" > Extracting per-site features and converting them to CA07 standard coordinates...")
        mutation_report = []
        analyze_len = len(reference_seq)

        for i in range(analyze_len):
            src_top, src_freq, src_counts = get_valid_aa_counts(aligned_source, i)
            rec_top, rec_freq, rec_counts = get_valid_aa_counts(aligned_recovered, i)

            if src_top is None or rec_top is None:
                continue

            # Wet-lab screening thresholds
            is_mutation = (src_top != rec_top)
            is_stable_in_rec = (rec_freq > 0.70)
            src_total_valid = sum(src_counts.values())
            src_count_of_rec_feature = src_counts[rec_top] if rec_top in src_counts else 0
            is_rare_in_source = ((src_count_of_rec_feature / src_total_valid) < 0.30) if src_total_valid > 0 else False

            if is_mutation and is_stable_in_rec and is_rare_in_source:
                ref_aa_char = reference_seq[i]
                src_display = '-' if src_top == '-' else src_top
                rec_display = '-' if rec_top == '-' else rec_top

                #  CA07 standard numbering conversion
                raw_index = i + 1  # original 1-based index
                standard_index = raw_index - 17  # subtract the 17 signal-peptide residues

                # Determine the protein domain
                if standard_index <= 0:
                    domain_info = "Signal Peptide"
                    display_pos = f"SP_{raw_index}"
                elif standard_index <= 327:
                    domain_info = "HA1"
                    display_pos = f"HA1_{standard_index}"
                else:
                    domain_info = "HA2"
                    ha2_idx = standard_index - 327
                    display_pos = f"HA2_{ha2_idx}"

                # Build the mutation tag (for example D275Y)
                if standard_index > 0:
                    mutation_tag = f"{src_display}{standard_index}{rec_display}"
                else:
                    mutation_tag = f"{src_display}(SP{raw_index}){rec_display}"

                mutation_report.append({
                    'Raw_Index': raw_index,
                    'Standard_Index': standard_index,
                    'Protein_Domain': domain_info,
                    'Domain_Position': display_pos,
                    'CA07_Ref_AA': ref_aa_char,
                    'Source_AA': src_display,
                    'Source_Freq': f"{src_freq:.2%}",
                    'Recovered_AA': rec_display,
                    'Recovered_Freq': f"{rec_freq:.2%}",
                    'Standard_Mutation_Tag': mutation_tag,
                    'Type': 'Deletion' if rec_display == '-' else 'Substitution'
                })

        # Save the results
        m_df = pd.DataFrame(mutation_report)
        out_csv = os.path.join(st_dir, f"{st}_LAB_VERIFIED_MUTATION_FINGERPRINT.csv")

        if not m_df.empty:
            m_df.to_csv(out_csv, index=False, encoding='utf-8-sig')
            n_subs = len(m_df[m_df['Type'] == 'Substitution'])
            n_dels = len(m_df[m_df['Type'] == 'Deletion'])
            print(f" [OK] Found {len(m_df)} significant features (Subs: {n_subs}, Dels: {n_dels})")
            print(f" [Saved] The wet-lab-level calibration results were exported to:\n   -> {out_csv}")
        else:
            print(f" [Info] No significant feature above the thresholds was found for {st}.")

    print("\n" + "=" * 70)
    print("Microscopic mutation fingerprint analysis (absolute calibration) complete")
    print("=" * 70)


if __name__ == "__main__":
    microscopic_feature_analysis()
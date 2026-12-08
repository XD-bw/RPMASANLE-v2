import os
import pandas as pd
import re
import csv
from Bio import SeqIO
from Bio.Seq import Seq  # used to translate DNA into protein

# Relocate the whole project by setting RPMASANLE_ROOT.
PROJ = os.environ.get("RPMASANLE_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.path.join(PROJ, "data")
OUT_ROOT = os.path.join(PROJ, "outputs")

CSV_FILE = os.path.join(DATA_ROOT, "GISAID_IAV_Total_Merged.csv")
FASTA_FILE = os.path.join(DATA_ROOT, "GISAID_HA_Protein_Translated_All.fasta")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = DATA_ROOT
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)
FINAL_FILE = os.path.join(DATA_DIR, "final_sampled_data_GISAID.csv")


# 2. Helper mapping and repair functions
def map_host(raw_host):
    """
    Strict host filtering rules: avoid misclassifying guinea pig as swine, and drop environmental samples and laboratory models.
    """
    host_str = str(raw_host).lower().strip()

    # [filter rule] drop easily misclassified organisms, common laboratory models and non-biological environmental samples
    if re.search(r'\b(guinea pig|ferret|mouse|mice|rat|hamster|macaque|egg|embryo|environment|environmental)\b',
                 host_str):
        return 'unknown'

    # human
    if re.search(r'\b(human|homo sapiens|patient|man|woman|person)\b', host_str):
        return 'human'
    # swine
    elif re.search(r'\b(swine|pig|pigs|porcine|sus scrofa|boar)\b', host_str):
        return 'swine'
    # avian
    elif re.search(
            r'\b(avian|bird|birds|chicken|duck|goose|turkey|gallus|mallard|anas|poultry|pigeon|quail|ostrich|pheasant|teal|gull|waterfowl|fowl|columba|cygnus)\b',
            host_str):
        return 'avian'

    return 'unknown'


def extract_year(date_str):
    match = re.search(r'(\d{4})', str(date_str))
    if match:
        return int(match.group(1))
    return -1


def robust_extract_subtype(raw_subtype):
    """Clean GISAID subtypes and flag mixed infections."""
    st = str(raw_subtype).upper().strip().replace("A / ", "").replace("A/", "").replace(" ", "")
    if 'MIXED' in st:
        return "MIXED"

    match_hn = re.search(r'(H\d+N\d+)', st)
    if match_hn:
        return match_hn.group(1)
    return "UNKNOWN"


def extract_longest_valid_protein(seq_str):
    """
    Main processing logic: if asterisks are mixed into the protein sequence, split it and keep the longest fragment.
    """
    if '*' not in seq_str:
        return seq_str
    chunks = seq_str.split('*')
    return max(chunks, key=len)


# 3. Cleaning and construction pipeline
def main():
    print("=" * 65)
    print("GISAID strict funnel cleaning and balanced sampling pipeline")
    print("=" * 65)

    # Step A: read the CSV and build the metadata dictionary
    print("1. Parsing GISAID CSV metadata...")
    metadata_dict = {}
    csv_count = 0
    with open(CSV_FILE, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            if i == 0 or len(row) < 25: continue

            acc_id = row[0].strip()
            if not acc_id.startswith("EPI_ISL_"): continue

            subtype = robust_extract_subtype(row[12])
            host = map_host(row[19])
            year = extract_year(row[24])

            metadata_dict[acc_id] = {'subtype': subtype, 'host': host, 'year': year}
            csv_count += 1
    print(f"   -> extracted {csv_count} metadata records.\n")

    # Step B: read the FASTA and run sequence-level quality control
    print("2. Parsing the full protein FASTA and repairing sequences...")
    merged_data = []
    rescued_count = 0

    with open(FASTA_FILE, "r") as f:
        for record in SeqIO.parse(f, "fasta"):
            match = re.search(r'(EPI_ISL_\d+)', record.id)
            if not match: continue

            base_id = match.group(1)
            raw_seq_str = str(record.seq).upper()
            seq_str = raw_seq_str.replace('-', '').rstrip('*')

            if '*' in seq_str:
                seq_str = extract_longest_valid_protein(seq_str)
                rescued_count += 1

            # Keep only sequences with a plausible length and acceptable quality
            if 400 <= len(seq_str) <= 600 and seq_str.count('X') <= 1:
                if base_id in metadata_dict:
                    meta = metadata_dict[base_id]
                    merged_data.append({
                        "accession": base_id,
                        "sequence": seq_str,
                        "host": meta['host'],
                        "subtype": meta['subtype'],
                        "year": meta['year']
                    })

    print(f"   ->  split handling triggered, recovered {rescued_count} sequences containing '*'.")

    # Funnel-style data cleaning
    print("\n3. Starting funnel-style data cleaning diagnostics...")
    df = pd.DataFrame(merged_data)
    if df.empty:
        print(" error: no data left after cleaning.")
        return

    print(f" [initial] records with matched metadata and length within 400-600: {len(df)} records")

    # [filter 1] remove duplicates
    df = df.drop_duplicates(subset=['sequence'])
    print(f" [filter 1] remaining after dropping 100% identical duplicate sequences: {len(df)} records")

    # [filter 2] unknown host
    df = df[df['host'] != 'unknown']
    print(f" [filter 2] remaining after strictly removing irrelevant/unknown hosts (including laboratory models and environmental samples): {len(df)} records")

    # [filter 3] unknown or mixed subtype
    df = df[(df['subtype'] != "UNKNOWN") & (df['subtype'] != "MIXED")]
    print(f" [filter 3] remaining after removing unknown subtypes and mixed infections: {len(df)} records")

    # [filter 4] split by year
    source_mask = (df['year'] >= 2009) & (df['year'] <= 2021)
    target_mask = (df['year'] >= 2022) & (df['year'] <= 2026)
    df.loc[source_mask, 'domain'] = 'source'
    df.loc[target_mask, 'domain'] = 'target'
    df = df[source_mask | target_mask].copy()
    print(f" ↘ [filter 4] remaining after removing records outside the specified year ranges (including missing year): {len(df)} records\n")

    print(f"Overall distribution per domain after cleaning (before sampling):\n{df.groupby(['domain', 'host']).size().unstack(fill_value=0)}\n")

    # Balanced sampling
    print("4. Running class-balanced sampling...")
    SAMPLE_CAPS = {
        ('source', 'human'): 2400,
        ('source', 'swine'): 2400,
        ('source', 'avian'): 2000,
        ('target', 'human'): 5800,
        ('target', 'swine'): 3400,
        ('target', 'avian'): 3000
    }

    final_sampled_list = []
    for (dom, host), cap in SAMPLE_CAPS.items():
        subset = df[(df['domain'] == dom) & (df['host'] == host)]

        if len(subset) > cap:
            subset = subset.sample(n=cap, random_state=42)
        else:
            print(f" [warning] {dom}-{host} has fewer records than the target ({len(subset)}/{cap}); keeping all records.")

        final_sampled_list.append(subset)
        print(f" > [{dom}-{host}] target: {cap:4d} | kept: {len(subset):4d} records")

    final_df = pd.concat(final_sampled_list).reset_index(drop=True)

    # Append the VIP CA07 reference sequence
    print("\n5. Appending the CA07 reference sequence: A/California/07/2009_HA ...")
    ca07_dna = "ATGAAGGCAATACTAGTAGTTCTGCTATATACATTTGCAACCGCAAATGCAGACACATTATGTATAGGTTATCATGCGAACAATTCAACAGACACTGTAGACACAGTACTAGAAAAGAATGTAACAGTAACACACTCTGTTAACCTTCTAGAAGACAAGCATAACGGGAAACTATGCAAACTAAGAGGGGTAGCCCCATTGCATTTGGGTAAATGTAACATTGCTGGCTGGATCCTGGGAAATCCAGAGTGTGAATCACTCTCCACAGCAAGCTCATGGTCCTACATTGTGGAAACACCTAGTTCAGACAATGGAACGTGTTACCCAGGAGATTTCATCGATTATGAGGAGCTAAGAGAGCAATTGAGCTCAGTGTCATCATTTGAAAGGTTTGAGATATTCCCCAAGACAAGTTCATGGCCCAATCATGACTCGAACAAAGGTGTAACGGCAGCATGTCCTCATGCTGGAGCAAAAAGCTTCTACAAAAATTTAATATGGCTAGTTAAAAAAGGAAATTCATACCCAAAGCTCAGCAAATCCTACATTAATGATAAAGGGAAAGAAGTCCTCGTGCTATGGGGCATTCACCATCCACCTACTAGTGCTGACCAACAAAGTCTCTATCAGAATGCAGATGCATATGTTTTTGTGGGGTCATCAAGATACAGCAAGAAGTTCAAGCCGGAAATAGCAATAAGACCCAAAGTGAGGGATCAAGAAGGGAGAATGAACTATTACTGGACACTAGTAGAGCCGGGAGACAAAATAACATTCGAAGCAACTGGAAATCTAGTGGTACCGAGATATGCATTCGCAATGGAAAGAAATGCTGGATCTGGTATTATCATTTCAGATACACCAGTCCACGATTGCAATACAACTTGTCAAACACCCAAGGGTGCTATAAACACCAGCCTCCCATTTCAGAATATACATCCGATCACAATTGGAAAATGTCCAAAATATGTAAAAAGCACAAAATTGAGACTGGCCACAGGATTGAGGAATATCCCGTCTATTCAATCTAGAGGCCTATTTGGGGCCATTGCCGGTTTCATTGAAGGGGGGTGGACAGGGATGGTAGATGGATGGTACGGTTATCACCATCAAAATGAGCAGGGGTCAGGATATGCAGCCGACCTGAAGAGCACACAGAATGCCATTGACGAGATTACTAACAAAGTAAATTCTGTTATTGAAAAGATGAATACACAGTTCACAGCAGTAGGTAAAGAGTTCAACCACCTGGAAAAAAGAATAGAGAATTTAAATAAAAAAGTTGATGATGGTTTCCTGGACATTTGGACTTACAATGCCGAACTGTTGGTTCTATTGGAAAATGAAAGAACTTTGGACTACCACGATTCAAATGTGAAGAACTTATATGAAAAGGTAAGAAGCCAGCTAAAAAACAATGCCAAGGAAATTGGAAACGGCTGCTTTGAATTTTACCACAAATGCGATAACACGTGCATGGAAAGTGTCAAAAATGGGACTTATGACTACCCAAAATACTCAGAGGAAGCAAAATTAAACAGAGAAGAAATAGATGGGGTAAAGCTGGAATCAACAAGGATTTACCAGATTTTGGCGATCTATTCAACTGTCGCCAGTTCATTGGTACTGGTAGTCTCCCTGGGGGCAATCAGTTTCTGGATGTGCTCTAATGGGTCTCTACAGTGTAGAATATGTATTTAA"
    ca07_protein = str(Seq(ca07_dna).translate()).rstrip('*')

    vip_record = {
        "accession": "VIP_A_California_07_2009",
        "sequence": ca07_protein,
        "host": "human",
        "subtype": "H1N1",
        "year": 2009,
        "domain": "source"
    }

    # Drop any pre-existing duplicate CA07 record, then append
    vip_seqs = {ca07_protein}
    final_df = final_df[~final_df['sequence'].isin(vip_seqs)]
    vip_df = pd.DataFrame([vip_record])
    final_df = pd.concat([final_df, vip_df], ignore_index=True)

    print(f"appended CA07 reference sequence ({len(ca07_protein)} aa)")

    # Build UIDs and save the output files
    final_df['uid'] = [f"id_{i:05d}" for i in range(len(final_df))]

    final_df.to_csv(FINAL_FILE, index=False, encoding='utf-8-sig')
    print(f"\n[done] final high-quality dataset saved: {len(final_df)} records -> {FINAL_FILE}")


if __name__ == "__main__":
    main()
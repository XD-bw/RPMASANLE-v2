# -*- coding: utf-8 -*-
"""
config.py - shared paths and constants for the replication-index pipeline.

The index runs after 01_build_ha_dataset.py (dataset) and
02_extract_esm2_embeddings.py / 03_train_rpmasanle.py (features, checkpoints);
12_compute_replication_index.py consumes those artefacts and
13_replication_statistics.py builds tables, statistics, figures and ablations.

Paths follow RPMASANLE_ROOT (default: the repository root, that is, the directory
that contains code/ and results/). Section 2 sets the output root, which the
RCPI_ROOT environment variable can override.
"""
import os
# This file lives in code/analysis/, so the repository root is three levels above it.
WORK_ROOT = os.environ.get("RPMASANLE_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.path.join(WORK_ROOT, "data")     # inputs
OUT_ROOT  = os.path.join(WORK_ROOT, "outputs")  # generated artefacts
GISAID_ROOT = OUT_ROOT
# Outputs of the upstream scripts (reused as-is, not regenerated)
GISAID_CSV = os.path.join(DATA_ROOT, "final_sampled_data_GISAID.csv")  # 01_build_ha_dataset.py
FEAT_DIR   = os.path.join(OUT_ROOT, "features_output_GISAID")          # 02_extract_esm2_embeddings.py
CKPT_DIR   = os.path.join(OUT_ROOT, "checkpoints_gisaid")              # 03_train_rpmasanle.py
ESM2_DIR   = os.path.join(DATA_ROOT, "esm2_model")                     # ESM-2 650M
ROOT = os.environ.get("RCPI_ROOT", os.path.join(OUT_ROOT, "RCPI_output"))   # to relocate the output temporarily: set RCPI_ROOT=...
CACHE   = os.path.join(ROOT, "cache")
RESULTS = os.path.join(ROOT, "results")
for _d in (CACHE, RESULTS):
    os.makedirs(_d, exist_ok=True)
# Growth-curve figure, used only when LABEL_SOURCE = "figure" (first existing candidate).
_FIG_CANDIDATES = [
    os.path.join(WORK_ROOT, "Figure1.pdf"),             # <repo>/Figure1.pdf
    os.path.join(DATA_ROOT, "Figure1.pdf"),             # <repo>/data/Figure1.pdf
    os.path.join(ROOT, "Figure1.pdf"),                  # <repo>/outputs/RCPI_output/Figure1.pdf
]
FIGURE1_PDF = next((os.path.normpath(p) for p in _FIG_CANDIDATES if os.path.exists(p)),
                   os.path.normpath(_FIG_CANDIDATES[0]))
# 3. Experimental label source
# Raw GraphPad Prism titres are preferred (more accurate than reading the figure
# and they separate the two different WT curves). A Prism project may be the
# .prism file (a ZIP container) or the folder it was unzipped into; detected automatically.
#
#   LABEL_SOURCE = "prism"  -> raw Prism data (recommended)
#   LABEL_SOURCE = "figure" -> read the labels from Figure 1.pdf
#
#   WT_MODE = "unified"  -> one WT baseline for every mutant
#   WT_MODE = "own"      -> each mutant against the WT of its own batch
LABEL_SOURCE = "prism"
WT_MODE      = "unified"
def prism_ok(p):
    """Return True if p is a usable Prism project (.prism file or unzipped folder)."""
    if os.path.isfile(p):
        return True
    return os.path.isdir(p) and os.path.exists(os.path.join(p, "document.json"))
_PRISM_CANDIDATES = [
    os.path.join(WORK_ROOT, "CA07_HA_mutations"),           # the unzipped folder
    os.path.join(WORK_ROOT, "CA07_HA_mutations.prism"),     # the .prism file itself
    os.path.join(DATA_ROOT, "CA07_HA_mutations"),
    os.path.join(DATA_ROOT, "CA07_HA_mutations.prism"),
    os.path.join(ROOT, "CA07_HA_mutations"),
    os.path.join(ROOT, "CA07_HA_mutations.prism"),
]
PRISM_FILE = next((os.path.normpath(p) for p in _PRISM_CANDIDATES if prism_ok(p)),
                  os.path.normpath(_PRISM_CANDIDATES[0]))
# 4. Constants
WT_ACCESSION = "VIP_A_California_07_2009"   # CA07 wild type appended by 01_build_ha_dataset.py
TIMES        = [6, 12, 24, 48, 72]          # growth-curve time points (hours)
AA           = "ACDEFGHIKLMNPQRSTVWY"
SEED         = 7                            # seed for the random background mutations (fixed)
N_BACKGROUND = 400                          # number of random background mutations (z-scoring)
WINDOWS      = [7, 15, 30]                  # ESM-2 local window half-widths (±w residues)
# The 17 experimental mutations: (name, CA07 position 1-based, WT residue, mutant residue)
# 16 candidate sites / 17 variants (site HA1 185 was made as both S185T and S185I)
MUTATIONS = [
    ("N129D",   146, "N", "D"), ("E506D",   523, "E", "D"),
    ("Q189E",   206, "Q", "E"), ("N156K",   173, "N", "K"),
    ("L(SP8)M",   8, "L", "M"), ("K130N",   147, "K", "N"),
    ("V250A",   267, "V", "A"), ("L161I",   178, "L", "I"),
    ("A186T",   203, "A", "T"), ("E224A",   241, "E", "A"),
    ("K54Q",     71, "K", "Q"), ("R259K",   276, "R", "K"),
    ("K308R",   325, "K", "R"), ("I418V",   435, "I", "V"),
    ("P137S",   154, "P", "S"),
    ("S185T",   202, "S", "T"), ("S185I",   202, "S", "I"),
]
# N156K was not rescued: S is computed and reported, but there is no delta, so it stays out of the correlation statistics.
NO_GROWTH = ["N156K"]
EXCLUDED  = []      # legacy name: no variant is excluded from the computation
NEUTRAL  = ["K54Q", "K308R", "N129D"]   # the three absent from the main Figure 1 panel (Prism supplementary data only)
# The two training configurations used by the LMMD term (name from 03_train_rpmasanle.py, residual protection on/off)
LMMD_CONFIGS = [("RPMASANLE", True), ("LMMD_only", False)]
# All four configurations used for the ablation comparison
ALL_CONFIGS  = [("baseline", False), ("residual_only", True),
                ("LMMD_only", False), ("RPMASANLE", True)]
LABEL_COL = "d_mean_24_72"              # primary label: mean delta over 24/48/72 h
# Index definition (paper Section 5.1): S = S1 + S2 + W_ESM2 * S3
#   S1 bottleneck projection along non-human -> human, S2 attention projection
#   along the LDA human direction, S3 local-window (±7/±15/±30) perturbation.
# Each component is divided by its own background sd (400 random mutations, ddof=0).
# W_ESM2 = 1 gives the equal weights used in the paper (Table 5, 16/16 rows).
W_ESM2 = 1.0
# 5. Pre-flight checks
def check_inputs(need_checkpoints=True):
    """Check that the upstream artefacts exist; report which script to run when one is missing."""
    items = [
        ("01_build_ha_dataset.py", GISAID_CSV, "data table final_sampled_data_GISAID.csv"),
        ("02_extract_esm2_embeddings.py", os.path.join(FEAT_DIR, "source_features.pt"), "source-domain features"),
        ("02_extract_esm2_embeddings.py", os.path.join(FEAT_DIR, "target_features.pt"), "target-domain features"),
        ("ESM-2 model", os.path.join(ESM2_DIR, "pytorch_model.bin"), "ESM-2 weights"),
    ]
    if need_checkpoints:
        for cfg, _ in ALL_CONFIGS:
            items.append(("03_train_rpmasanle.py",
                          os.path.join(CKPT_DIR, f"trial_0_{cfg}.pth"),
                          f"{cfg} weights"))
    print("=" * 78)
    print("Pre-flight check (artefacts of the existing pipeline, reused as-is)")
    print("=" * 78)
    missing = []
    for who, path, desc in items:
        ok = os.path.exists(path)
        print(f"  [{'OK ' if ok else 'MISS'}] {desc:26s} {path}")
        if not ok:
            missing.append((who, path, desc))
    if missing:
        print("\nThe following inputs are missing; run the corresponding script first:")
        for who, path, desc in missing:
            print(f"  - {desc}  ->  run this script first: {who}")
        return False
    print("  -> all inputs present")
    print(f"  Output directory: {ROOT}\n")
    return True
if __name__ == "__main__":
    check_inputs()
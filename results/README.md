# Result tables

Each manuscript item maps to the script that draws it and to the data files shipped here.

| Manuscript item | Script | Data in this repository |
| --- | --- | --- |
| Fig. 1 | `code/figures/fig1_01_plot_dataset_model.py` | Cohort and stage counts are carried by the script; the diagram is drawn from the manuscript numbers. |
| Fig. 2a–e | `code/figures/fig2_01_plot_classification_performance.py` | Six aggregate tables: `figure_source_data/Fig2a_target_PRf1_per_config_seed_host.csv`, `Fig2c_classifier_ladder_cnn_per_seed.csv`, `Fig2c_classifier_ladder_mlp_per_trial.csv`, `Fig2d_similarity_tiers_per_seed.csv`, `Fig2e_ari_same_checkpoints.csv` and `baselines/gap/gap_results.csv`. |
| Fig. 3 | `code/figures/fig3_01_plot_divergence_set.py` | `figure_source_data/Fig3_divergence_summary.csv`; the same aggregate counts are set in the script and checked by its `validate()` routine. |
| Fig. 4 | Composition panels plotted from `figure_source_data/FigS1_profile_composition.csv`; structural panels rendered in PyMOL 3.1 from PDB 3LZG and assembled in a vector editor. | `figure_source_data/FigS1_profile_composition.csv`; `sites/H1N1_SCI_Profile.pdf`, `sites/H1N1_SCI_Profile.png` (site map and labelling) and `sites/H1N1_LAB_VERIFIED_MUTATION_FINGERPRINT.csv`. |
| Fig. 5 | `code/figures/fig5_01_plot_replication_index.py` | `replication_index/S_results.csv` and `replication_index/bg_S_components.npz`. |
| Table 1 | `code/analysis/13_replication_statistics.py` | `replication_index/S_results.csv` (S, ranks, phenotype classes) and `replication_index/statistics.txt`. |
| Fig. 6 | Growth curves drawn in GraphPad Prism 10; statistics computed by `code/analysis/13_replication_statistics.py`. | `replication_index/prism_raw_long.csv` (raw growth-curve readings) and `replication_index/statistics.txt`. |
| Fig. S1 | `code/figures/figS1_01_plot_full_site_profile.py` | `figure_source_data/FigS1_profile_composition.csv`. |
| Fig. S2 | Laboratory GFP-reporter fluorescence micrographs at 24 hpi; images acquired at a single magnification and exported with fixed intensity settings. | No numerical source data. |
| Table S1 | Numbering crosswalk (CA07, standard HA numbering, SP/HA1/HA2) and site–construct correspondence, typeset in the Supplementary Information. | — |
| Table S2 | `code/analysis/13_replication_statistics.py` | `figure_source_data/TableS2_dual_baseline_delta.csv` (S components plus Δ under both wild-type baselines), `replication_index/S_results.csv`, `replication_index/labels.csv`. |

Evaluation tables behind the classifier comparison and the three-group analysis are in `evaluation/`. The divergence set is distributed as an accession list only (`divergence_set/divergence_set_1584_accessions.csv`). The classifier outputs in `baselines/cnn/` contain aggregate scores per trial.

## Data use

Some files summarise GISAID records. Access to and reuse of GISAID-derived materials are subject to the GISAID Database Access Agreement and its publication restrictions; the divergence-set file lists accession numbers only, without host, subtype or year fields. The [MIT licence](../LICENSE) covers the source code in `code/`.

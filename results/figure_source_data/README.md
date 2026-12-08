# Source data

Aggregate tables used for the manuscript figures and tables. Error bars in Figure 2 show the population standard deviation across five trials.

| Item | Source table | Contents |
| --- | --- | --- |
| Fig. 2a | `Fig2a_target_PRf1_per_config_seed_host.csv` | Target-domain precision, recall and F1 by configuration, trial and host class. |
| Fig. 2b | `../baselines/gap/gap_results.csv` | Trial-level results for the temporal-gap comparison. |
| Fig. 2c | `Fig2c_classifier_ladder_cnn_per_seed.csv` and `Fig2c_classifier_ladder_mlp_per_trial.csv` | CNN and MLP trial scores. The baseline and full-model bars use macro-F1 calculated from the class scores in the panel 2a table. |
| Fig. 2d | `Fig2d_similarity_tiers_per_seed.csv` | Macro-F1 by similarity tier and trial. |
| Fig. 2e | `Fig2e_ari_same_checkpoints.csv` | Adjusted Rand index by configuration, trial, domain and layer; panel 2e uses the target-domain rows. |
| Fig. 3 | `Fig3_divergence_summary.csv` | Predicted host labels, subtype composition, annual divergence rates and the divergence-set definition for the 1,584-member set. |
| Fig. 4, Fig. S1 | `FigS1_profile_composition.csv` | Residue counts and frequencies at the 16 nominated sites for the source-human, divergent-ensemble and source-swine groups. Figure 4 uses the four focal sites; Fig. S1 shows all 16. |
| Table S2 | `TableS2_dual_baseline_delta.csv` | S components and S for the 17 scored constructs, with Δ at 24, 48 and 72 h, the 24–72 h mean and the area under the curve, under the pooled-batch (unified) and batch-paired (own) wild-type baselines. |

The three-group tables under `../evaluation/` provide a cross-check for the baseline, RPMASANLE and ESM-2 + MLP scores in Fig. 2c. The CNN scores come from `Fig2c_classifier_ladder_cnn_per_seed.csv`.

These tables report aggregate results only. The [results inventory](../README.md) lists the remaining manuscript items and the terms that apply to GISAID-derived materials.

# RPMASANLE

Code and supporting materials for the manuscript *Temporal adaptation of protein language embeddings prioritizes replication-enhancing substitutions in influenza haemagglutinin*.

## Repository contents

| Path | Contents |
| --- | --- |
| [code/analysis/](code/analysis/) | Numbered analysis scripts and the shared configuration. |
| [code/figures/](code/figures/) | Scripts for Figures 1, 2, 3, 5 and Supplementary Fig. S1. |
| `data/` | Inputs, not distributed with this repository: the curated dataset, the ESM-2 650M weights and, optionally, the GraphPad Prism project or `Figure1.pdf`. See [Study data and source data](#study-data-and-source-data). |
| `outputs/` | Everything the pipeline writes: features, checkpoints, evaluation tables, the gap and CNN panels, the replication-index results and the figure panels. Created on the first run. |
| `results/` | Archived copies of selected `outputs/` artefacts and the source tables behind the manuscript figures and tables. See [Result tables](results/README.md). |
| `requirements-demo.txt` | Dependencies for the figure scripts. |
| `requirements.txt` | Dependencies for the analysis. |
| `LICENSE` | MIT licence for the source code in `code/`. |

Run the commands below from the repository root (the directory containing this README). Set `RPMASANLE_ROOT` to run the pipeline against a different root; `RCPI_ROOT` relocates only the replication-index output.

## Study data and source data

The study sample comprises 19,000 GISAID records, with 6,800 in the source domain and 12,200 in the target domain. A separate reference record is assigned to the source domain, giving 6,801 source-domain rows in the saved feature file. The training script passes all 6,801 rows to its data loader.

[Figure 2 source data](results/figure_source_data/README.md) lists the tables used for panels a–e. The [results inventory](results/README.md) maps each manuscript figure and table to its script and data file.

Table 1 and Supplementary Table S2 are summarised in `results/figure_source_data/TableS2_dual_baseline_delta.csv`, which holds the S components, the S values and the replication gain Δ under both wild-type baselines. The statistics quoted in the text are in `results/replication_index/statistics.txt` and are reproduced by `code/analysis/13_replication_statistics.py`.

The divergence set is distributed as an accession list only (`results/divergence_set/divergence_set_1584_accessions.csv`); per-record host, subtype and year fields are not redistributed. GISAID-derived materials remain subject to the GISAID Database Access Agreement.

The replication-index labels can be rebuilt without the GraphPad Prism project, because `13_replication_statistics.py` accepts the long-table export (`sheet, series, x, replicate, value`) as its label source and reads `results/replication_index/prism_raw_long.csv` when the pipeline has not produced one:

```sh
python code/analysis/13_replication_statistics.py --labels-csv results/replication_index/prism_raw_long.csv --no-ablation
```

## Reproducing Figures 1 and 2

From the repository root, in a Python 3.11 or newer environment:

```sh
python -m pip install -r requirements-demo.txt
python code/figures/fig1_01_plot_dataset_model.py
python code/figures/fig2_01_plot_classification_performance.py
```

The Figure 1 script writes the cohort and model diagram to `outputs/fig1/`. It calls [the panel alignment check](code/figures/fig1_02_check_panel_alignment.py) automatically.

The Figure 2 script reads the six aggregate tables and writes the five-panel figure to `outputs/fig2_demo/` as `Fig2_revised_review.pdf`, `Fig2_revised_review.svg` and `Fig2_revised_review.png` (600 dpi); `Fig2_revised_preview.png` (230 dpi) shows the same figure.

Panel b is plotted separately by [the temporal-gap script](code/figures/fig2_02_plot_temporal_gap.py):

```sh
python code/figures/fig2_02_plot_temporal_gap.py --csv results/baselines/gap/gap_results.csv --english
```

Without `--csv` the script reads `outputs/gap_stress/gap_results.csv` (written by `10_temporal_gap_stress.py`) and falls back to the archived table in `results/baselines/gap/`. Output goes to `outputs/gap_stress/curves/`. The optional [adjusted Rand index utility](code/figures/fig2_03_compute_panel_e_ari.py) recalculates panel e for a supplied feature matrix and label vector; the plotting script reads the tabulated values directly.

## Reproducing Figures 3, 5 and Supplementary Fig. S1

```sh
python code/figures/fig3_01_plot_divergence_set.py      # -> outputs/fig3/
python code/figures/fig5_01_plot_replication_index.py   # -> outputs/fig5/
python code/figures/figS1_01_plot_full_site_profile.py  # -> outputs/figS1/
```

The aggregate counts for Fig. 3 are carried by `fig3_01_plot_divergence_set.py` itself, validated by its `validate()` routine, and are mirrored in `results/figure_source_data/Fig3_divergence_summary.csv`; Fig. S1 reads `results/figure_source_data/FigS1_profile_composition.csv` directly. Figure 5 reads `results/replication_index/S_results.csv` and `bg_S_components.npz`, preferring the pipeline copies under `outputs/RCPI_output/results/` when those exist. Figures 3 and 5 accept `--out DIR`; Fig. S1 writes to `outputs/figS1/`.

## Figures 4 and 6 and the replication index

The structural panels of Fig. 4 were rendered in PyMOL 3.1 from the H1 trimer of PDB 3LZG and assembled with the residue-composition panels, which are plotted from `results/figure_source_data/FigS1_profile_composition.csv`.

The Fig. 6 growth curves were drawn in GraphPad Prism 10 from the raw readings in `results/replication_index/prism_raw_long.csv`. The S values, the correlation statistics, the ablation and the LMMD comparison are reproduced by `code/analysis/13_replication_statistics.py`.

## Software environment

The reported training runs used Python 3.10.19 with PyTorch 2.11.0 (2.11.0.dev20251216+cu128); numerical equivalence between that build and the stable release was not established. The figure scripts and the replication-index statistics were re-run on Python 3.13.9 with the versions in `requirements*.txt` and reproduce the archived tables and `statistics.txt` unchanged. The manuscript records PyMOL 3.1 and GraphPad Prism 10. The pretrained ESM-2 model used in the study is available separately from the [model repository](https://huggingface.co/biohub/esm2_t33_650M_UR50D). Replotting Figures 1, 2, 3, 5 and S1 requires only the aggregate tables.

## Access and licence

The GitHub repository is private during peer review. At submission, the authors provide the editors and reviewers with a copy of the code through the journal's submission system.

The accompanying Zenodo deposit is restricted during peer review and stores supporting analysis artefacts. Raw GISAID sequences are not redistributed. Editors and reviewers may contact the corresponding authors regarding access; reuse of GISAID-derived materials remains subject to the GISAID Database Access Agreement and its publication restrictions.

The [MIT licence](LICENSE) covers the source code in `code/`. Data-use terms are described in the [results inventory](results/README.md#data-use).

## Correspondence

Jing Li (<lj-pbs@163.com>) and Yongguang Yu (<ygyu@bjtu.edu.cn>).

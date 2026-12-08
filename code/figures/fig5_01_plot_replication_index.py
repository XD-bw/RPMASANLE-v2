# -*- coding: utf-8 -*-
"""Fig. 5: decomposition of the replication index S.

a S1/S2/S3 decomposition of the 17 scored constructs, ordered by S
b agreement between the two domain-adaptation components (Pearson r)
c null distribution of S1/S2/S3/S from 400 random single substitutions, with the
  scored constructs marked
Inputs: S_results.csv and bg_S_components.npz, read from
<ROOT>/outputs/RCPI_output/results when the pipeline has produced them, and from
<ROOT>/results/replication_index otherwise.
Outputs: <ROOT>/outputs/fig5/Fig5_all_labels_S_index.{png,pdf,svg,tiff}.
"""
import io
import argparse
import json
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

try:
    from fig1_02_check_panel_alignment import require_matplotlib_panel_alignment
    HAS_ALIGN = True
except Exception:
    HAS_ALIGN = False

# Pipeline output first, archived copy second.
ROOT = os.environ.get("RPMASANLE_ROOT") or os.path.dirname(os.path.dirname(HERE))
RESULT_DIRS = [os.path.join(ROOT, "outputs", "RCPI_output", "results"),
               os.path.join(ROOT, "results", "replication_index")]


def result_file(name):
    for directory in RESULT_DIRS:
        candidate = os.path.join(directory, name)
        if os.path.isfile(candidate):
            return candidate
    return os.path.join(RESULT_DIRS[-1], name)


parser = argparse.ArgumentParser()
parser.add_argument('--out', default=os.path.join(ROOT, "outputs", "fig5"))
OUT_DIR = parser.parse_args().out
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.8,
    "legend.frameon": False,
})

# S component colours: S1 navy, S2 teal, S3 orange.
C1, C2, C3, CT = "#3C5488", "#42949E", "#EE7D0F", "#1F1F1F"

S = pd.read_csv(result_file("S_results.csv"))
S = S[S["Mutation"] != "K142R"]              # K142R is outside the scored panel
S = S.sort_values("Rank_S")
bg = np.load(result_file("bg_S_components.npz"), allow_pickle=True)

fig = plt.figure(figsize=(7.2, 4.7))
gs = fig.add_gridspec(2, 2, width_ratios=[1.65, 1.0], height_ratios=[1.0, 1.0],
                      wspace=0.32, hspace=0.55,
                      left=0.10, right=0.985, top=0.955, bottom=0.09)
ax_a = fig.add_subplot(gs[:, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[1, 1])
_b_pos = ax_b.get_position()
ax_b.set_position([_b_pos.x0, _b_pos.y0 - .045, _b_pos.width, _b_pos.height + .045])

# ---------- a stacked decomposition ----------
names = S["Mutation"].tolist()
y = np.arange(len(S))[::-1]
s1 = S["S1_bottleneck"].to_numpy(float)
s2 = S["S2_attention"].to_numpy(float)
s3 = S["S3_context"].to_numpy(float)
tot = S["S"].to_numpy(float)

left_pos = np.where(s1 > 0, 0, s1)  # positive parts grow rightwards from zero
# Each component is stacked from zero; negative parts grow leftwards.
for yi, a, b, c, tt in zip(y, s1, s2, s3, tot):
    lp, ln = 0.0, 0.0
    for v, col in ((a, C1), (b, C2), (c, C3)):
        if v >= 0:
            ax_a.barh(yi, v, left=lp, color=col, height=0.62, zorder=3)
            lp += v
        else:
            ax_a.barh(yi, v, left=ln, color=col, height=0.62, zorder=3)
            ln += v
    ax_a.scatter(tt, yi, marker="D", s=13, color=CT, zorder=5)
ax_a.axvline(0, color="#5B6672", lw=0.8, zorder=2)
ax_a.set_yticks(y)
ax_a.set_yticklabels(names, fontsize=6.0)
ax_a.set_xlabel("component contribution to S", fontsize=6.5)
ax_a.set_xlim(-3.9, 3.9)
ax_a.tick_params(axis="x", labelsize=6)
ax_a.legend([plt.Rectangle((0, 0), 1, 1, color=C1), plt.Rectangle((0, 0), 1, 1, color=C2),
             plt.Rectangle((0, 0), 1, 1, color=C3),
             plt.Line2D([], [], marker="D", ls="", color=CT, ms=4)],
            ["S1 bottleneck", "S2 attention", "S3 context (ESM-2)", "total S"],
            fontsize=5.6, loc="lower right", bbox_to_anchor=(0.99, 0.005), ncol=1,
            handletextpad=0.4, borderaxespad=0.1)
ax_a.set_title(f"ranked decomposition of the {len(S)} scored substitutions", fontsize=7,
               loc="left")

# ---------- b agreement between the components ----------
r_val, p_val = pearsonr(s1, s2)
ax_b.axhline(0, color="#DCE3EA", lw=0.6, zorder=1)
ax_b.axvline(0, color="#DCE3EA", lw=0.6, zorder=1)
ax_b.axvspan(0, 1.35, ymin=0.5, ymax=1.0, color="#EDF0F4", zorder=0)
ax_b.axvspan(-1.45, 0, ymin=0.0, ymax=0.5, color="#EDF0F4", zorder=0)
cols = np.where(tot > 0, "#C71919", "#2958DB")
ax_b.scatter(s1, s2, c=cols, s=22, edgecolor="none", zorder=3)
n_pp = int(((s1 > 0) & (s2 > 0)).sum())
n_nn = int(((s1 < 0) & (s2 < 0)).sum())
n_np = int(((s1 < 0) & (s2 > 0)).sum())
n_pn = int(((s1 > 0) & (s2 < 0)).sum())
_bbox = dict(fc="white", ec="none", alpha=0.9, pad=0.25)
ax_b.text(.06, 2.70, f"both positive\nn = {n_pp}", fontsize=5.6, ha="left",
          va="top", color="#1B2A3A", bbox=_bbox)
ax_b.text(-.06, -2.70, f"both negative\nn = {n_nn}", fontsize=5.6, ha="right",
          va="bottom", color="#1B2A3A", bbox=_bbox)
ax_b.text(-1.50, 2.70, f"attention only\nn = {n_np}", fontsize=5.6, ha="left",
          va="top", color="#42949E", bbox=_bbox)
ax_b.text(1.50, -2.70, f"bottleneck only\nn = {n_pn}", fontsize=5.6, ha="right",
          va="bottom", color="#3C5488", bbox=_bbox)
ax_b.text(1.50, -.82, f"Pearson r = {r_val:+.2f}\n(P = {p_val:.1e})",
          fontsize=6.0, va="top", ha="right",
          bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.25))
ax_b.set_xlabel("S1 (bottleneck)", fontsize=6.5)
ax_b.set_ylabel("S2 (attention)", fontsize=6.5)
ax_b.set_xlim(-1.6, 1.6)
ax_b.set_ylim(-2.8, 2.8)
ax_b.tick_params(labelsize=6)
ax_b.set_title("adaptation components agree", fontsize=7, loc="left")

# All point names use 4.2 pt (one point smaller); offsets are in physical points.
label_positions = {'L(SP8)M': [0.0, 14.0], 'V250A': [4.0, -16.0], 'I418V': [-4.0, 16.0], 'S185I': [4.0, -16.0], 'R259K': [4.0, -16.0], 'E224A': [-4.0, -16.0], 'E506D': [0.0, -16.0], 'S185T': [0.0, 16.0], 'N156K': [14.0, -20.0], 'N129D': [0.0, 16.0], 'K130N': [0.0, 16.0], 'A186T': [0.0, -16.0], 'K308R': [0.0, -16.0], 'K54Q': [0.0, -16.0], 'Q189E': [0.0, 16.0], 'P137S': [0.0, -16.0], 'L161I': [0.0, 16.0]}
for i, name in enumerate(names):
    dx, dy = np.asarray(label_positions.get(name, (8, 8)), dtype=float) * .8
    if name == 'K308R':
        dx += 4  # Keep the two nearby labels around the zero line separate.
    ax_b.annotate(name, (s1[i], s2[i]), textcoords='offset points', xytext=(dx, dy),
                  ha='center', va='center', fontsize=4.2, color='#5B6672',
                  bbox=dict(boxstyle='square,pad=0', fc='none', ec='none'),
                  arrowprops=dict(arrowstyle='-', color='#9DA7B3', lw=.45,
                                  linestyle=(0, (3, 2.4)),
                                  shrinkA=.8, shrinkB=4.5, capstyle='butt'))

# ---------- c background null distribution ----------
panels = [("S1", "S1_bg", "S1_bottleneck"), ("S2", "S2_bg", "S2_attention"),
          ("S3", "S3_bg", "S3_context"), ("S", "S_bg", "S")]
# Four small histograms share the panel height and the y axis.
gc = ax_c.get_subplotspec().subgridspec(1, 4, wspace=0.25)
for i, (tname, bk, refcol) in enumerate(panels):
    ax = fig.add_subplot(gc[i])
    b = np.asarray(bg[bk], float)
    ax.hist(b, bins=34, color="#D9D9D9", edgecolor="none", zorder=1)
    y0, y1 = ax.get_ylim()
    for v, sgn in zip(S[refcol].to_numpy(float), tot):
        ax.plot([v, v], [y1 * 0.74, y1 * 0.97], color=("#C71919" if sgn > 0 else "#2958DB"),
                lw=0.8, alpha=0.9, zorder=3, solid_capstyle="butt")
    ax.axvline(0, color="black", lw=0.7, ls="--", zorder=2)
    ax.set_yticks([])
    ax.set_xticks([-4, 0, 4] if tname == "S" else [-2, 0, 2])
    ax.tick_params(axis="x", labelsize=5.6)
    ax.spines["left"].set_visible(False)
    ax.set_title(tname, fontsize=6.2, pad=2.5)
    if i == 0:
        ax.set_ylabel("random mutants (n = 400)", fontsize=6.0)
ax_c.axis("off")

# ---------- panel labels, layout check, export ----------
fig.canvas.draw()
for ax, s in ((ax_a, "a"), (ax_b, "b"), (ax_c, "c")):
    bb = ax.get_position()
    fig.text(bb.x0 - 0.030, bb.y1 + 0.012, s, fontsize=10, fontweight="bold",
             ha="right", va="bottom")
fig.canvas.draw()
if HAS_ALIGN:
    try:
        require_matplotlib_panel_alignment(
            fig, json_out=os.path.join(OUT_DIR, "Fig5_all_labels_S_index.alignment.json"),
            overlay_svg=os.path.join(OUT_DIR, "Fig5_all_labels_S_index.alignment.svg"),
            tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=False)
        print("layout check: reported")
    except Exception as e:
        print("layout check failed:", e)

stem = os.path.join(OUT_DIR, "Fig5_all_labels_S_index")
for ext, kw in (("png", dict(dpi=600)), ("pdf", {}), ("svg", {}), ("tiff", dict(dpi=600))):
    fig.savefig(f"{stem}.{ext}", bbox_inches="tight", **kw)
fig.savefig(os.path.join(OUT_DIR, 'Fig5_all_labels_preview.png'), dpi=230,
            bbox_inches='tight', facecolor='white')
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
point_centres = ax_b.transData.transform(np.column_stack([s1, s2]))
marker_radius = np.sqrt(22) / 2 * fig.dpi / 72
text_point_overlaps = []
text_boxes = []
for artist in ax_b.texts:
    bounds = matplotlib.text.Text.get_window_extent(artist, renderer)
    if artist.get_bbox_patch() is not None:
        bounds = artist.get_bbox_patch().get_window_extent(renderer)
    text_boxes.append((artist.get_text(), bounds))
    for i, (px, py) in enumerate(point_centres):
        dx = max(bounds.x0-px, 0, px-bounds.x1)
        dy = max(bounds.y0-py, 0, py-bounds.y1)
        if np.hypot(dx, dy) <= marker_radius:
            text_point_overlaps.append([artist.get_text(), int(i)])
text_text_overlaps = []
for i, (label_a, box_a) in enumerate(text_boxes):
    for label_b, box_b in text_boxes[i+1:]:
        if box_a.overlaps(box_b):
            text_text_overlaps.append([label_a, label_b])
qa = {'b_text_point_overlaps': text_point_overlaps,
      'b_text_text_overlaps': text_text_overlaps,
      'b_label_count':len(names),
      'b_marker_count':len(point_centres),
      'annotation_scope': 'panel b offsets and plot height; point names at 4.2 pt.'}
annotations = [t for t in ax_b.texts if isinstance(t, matplotlib.text.Annotation)]
qa['all_names_labelled_once'] = sorted(t.get_text() for t in annotations) == sorted(names)
qa['point_name_font_size_pt'] = sorted(set(t.get_fontsize() for t in annotations))
qa['all_labels_have_leader_lines'] = all(t.arrow_patch is not None for t in annotations)
qa['all_leaders_have_no_arrowheads'] = all(
    isinstance(t.arrow_patch.get_arrowstyle(), matplotlib.patches.ArrowStyle.Curve)
    for t in annotations)
qa['all_leader_targets_match_data_points'] = all(
    np.array_equal(np.asarray(t.xy), np.array([s1[names.index(t.get_text())], s2[names.index(t.get_text())]]))
    for t in annotations)
_positive_label = next(t for t in ax_b.texts if t.get_text().startswith('both positive'))
_negative_label = next(t for t in ax_b.texts if t.get_text().startswith('both negative'))
qa['both_count_anchors_are_symmetric_about_origin'] = bool(np.allclose(
    np.asarray(_positive_label.get_position()) + np.asarray(_negative_label.get_position()), 0))
qa['minimum_visible_leader_length_pt'] = min(
    np.linalg.norm(t.arrow_patch.get_path().vertices[2] - t.arrow_patch.get_path().vertices[0]) * 72 / fig.dpi
    for t in annotations)
qa['all_leader_lines_are_dashed'] = all(
    t.arrow_patch.get_linestyle() == (0, (3, 2.4)) for t in annotations)
_end_gaps = []
_name_gaps = []
_line_gaps = []
for t in annotations:
    _path = t.arrow_patch.get_path().vertices
    _start, _end = _path[0], _path[2]
    _text_box = matplotlib.text.Text.get_window_extent(t, renderer)
    _text_dx = max(_text_box.x0 - _start[0], 0, _start[0] - _text_box.x1)
    _text_dy = max(_text_box.y0 - _start[1], 0, _start[1] - _text_box.y1)
    _name_gaps.append(float(np.hypot(_text_dx, _text_dy) * 72 / fig.dpi))
    _target = ax_b.transData.transform(t.xy)
    _end_gaps.append(float((np.linalg.norm(_end - _target) - marker_radius) * 72 / fig.dpi))
    _vector = _end - _start
    _fractions = np.clip((point_centres - _start) @ _vector / np.dot(_vector, _vector), 0, 1)
    _nearest = _start + _fractions[:, None] * _vector
    _line_gaps.extend(((np.linalg.norm(point_centres - _nearest, axis=1) - marker_radius) * 72 / fig.dpi).tolist())
qa['minimum_gap_from_leader_end_to_its_marker_edge_pt'] = min(_end_gaps)
qa['name_to_leader_gap_pt_range'] = [min(_name_gaps), max(_name_gaps)]
qa['minimum_gap_from_any_leader_to_any_marker_edge_pt'] = min(_line_gaps)
qa['all_leader_lines_clear_of_markers'] = min(_line_gaps) > 0
with open(os.path.join(OUT_DIR, 'Fig5_b_annotation_QA.json'), 'w', encoding='utf-8') as f:
    json.dump(qa, f, indent=2)
print('saved Fig5_all_labels_S_index.{png,pdf,svg,tiff}')

# -*- coding: utf-8 -*-
"""Fig. 1: HA cohort construction (a) and the RPMASANLE model (b).
Panel a draws the cohort flow: GISAID HA records, quality-control
filtering, the bracket that splits the data by collection year, and the
source and target domain cards with per-host counts. Panel b draws the
network chain, the two LMMD loss boxes, the residual connection and the
bottleneck, then the optimization, training-objective and model
selection notes. Cards are pale chips with dashed black frames; the
figure is drawn at 372 pt width, the single-column width of the journal.
"""
import io
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as MplPath
from matplotlib.patches import (Arc, Circle, Ellipse, FancyArrowPatch, PathPatch,
                                FancyBboxPatch, Polygon, Rectangle)

from fig1_02_check_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 6,
    "axes.linewidth": 0.8,
})

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.environ.get("FIG1_OUT_DIR", os.path.join(ROOT, "outputs", "fig1"))
os.makedirs(OUT_DIR, exist_ok=True)

# ---- Palette: ink, host and tint colours, plus the pale derivations ----
NAVY = "#1B2A3A"        # ink colour of the summary banner chip
INK = "#1B2A3A"
GREY = "#5B6672"
RED = "#C71919"        # residual connection
TEAL = "#42949E"       # LMMD callout, same as the swine colour
HUMAN = "#6B8EC4"
SWINE = "#42949E"
AVIAN = "#7E6BAA"
ORANGE = "#DD8452"
C_BLUE = "#DCE6F2"
C_BLU2 = "#E4EBF4"
C_WARM = "#FBEEDD"
C_GREY = "#EDEDED"
SRC_TINT = "#EDF2F8"
TGT_TINT = "#FBF6EC"

W, H = 372.0, 445.0
fig = plt.figure(figsize=(W / 72.0, H / 72.0))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def chip(x0, y0, w, h, fill, edge="none", lw=0.0, z=2, rs=3.0, dashed=False):
    p = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=%g" % rs,
                       facecolor=fill, edgecolor=edge, lw=lw, zorder=z,
                       linestyle=(0, (3.5, 2.2)) if dashed else "solid")
    ax.add_patch(p)
    return p


def dashbox(x0, y0, w, h, lw=0.9, z=3):
    p = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=2.5",
                       facecolor="none", edgecolor=INK, lw=lw, zorder=z,
                       linestyle=(0, (4, 2.6)))
    ax.add_patch(p)
    return p


def txt(x, y, s, fs=5.4, color=INK, bold=False, ha="center", va="center",
        z=7, italic=False):
    return ax.text(x, y, s, fontsize=fs, color=color,
                   fontweight="bold" if bold else "normal",
                   fontstyle="italic" if italic else "normal",
                   ha=ha, va=va, zorder=z)


def arrow(x0, y0, x1, y1, color=INK, lw=1.5, z=5, style="-|>", ms=8):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms,
                        color=color, lw=lw, zorder=z, shrinkA=0, shrinkB=0)
    ax.add_patch(a)


def brace(x0, x1, y, color=INK, lw=1.1, tick=4.5, z=5):
    ax.plot([x0, x0, x1, x1], [y, y + tick, y + tick, y], color=color, lw=lw, zorder=z)
    ax.plot([(x0 + x1) / 2, (x0 + x1) / 2], [y + tick, y], color=color, lw=lw, zorder=z)


def dotrow(x0, y, n, col, r=1.55, gap=3.5, z=6):
    for i in range(n):
        ax.add_patch(Circle((x0 + i * gap, y), r, facecolor=col, edgecolor="none", zorder=z))


def bellpair(cx, cy, wdt=38, hit=8, z=6):
    """Schematic source/target distributions with lightly shaded overlap."""
    xs = np.linspace(-wdt / 2, wdt / 2, 240)
    source_density = np.exp(-0.5 * ((xs + 5.4) / 5.2) ** 2)
    target_density = np.exp(-0.5 * ((xs - 5.4) / 5.2) ** 2)
    source_colour, target_colour = "#657E99", "#348F99"
    ax.plot([cx - wdt / 2, cx + wdt / 2], [cy, cy],
            color="#D3DFE5", lw=0.4, zorder=z - 0.3)
    ax.fill_between(cx + xs, cy, cy + hit * source_density,
                    color=source_colour, alpha=0.09, linewidth=0, zorder=z - 0.2)
    ax.fill_between(cx + xs, cy, cy + hit * target_density,
                    color=target_colour, alpha=0.11, linewidth=0, zorder=z - 0.1)
    ax.fill_between(cx + xs, cy, cy + hit * np.minimum(source_density, target_density),
                    color="#4A8F99", alpha=0.12, linewidth=0, zorder=z)
    ax.plot(cx + xs, cy + hit * source_density, color=source_colour,
            lw=0.9, ls=(0, (2.4, 1.8)), dash_capstyle="round", zorder=z + 0.2)
    ax.plot(cx + xs, cy + hit * target_density, color=target_colour,
            lw=1.05, solid_capstyle="round", zorder=z + 0.3)
    # Two inward arrows mark the alignment between the distributions.
    symbol_y = cy - 2.8
    arrow(cx - 6.7, symbol_y, cx - 1.6, symbol_y, color=source_colour,
          lw=0.65, style="->", ms=4, z=z + 0.5)
    arrow(cx + 6.7, symbol_y, cx + 1.6, symbol_y, color=target_colour,
          lw=0.65, style="->", ms=4, z=z + 0.5)


def stacked(x, y, w, h, fill, n=3, off=2.6):
    for i in range(n - 1, 0, -1):
        chip(x + i * off, y + i * off, w, h, fill=fill, edge=INK, lw=0.5, z=3 + i * 0.01)
    chip(x, y, w, h, fill=fill, edge=INK, lw=0.7, z=3 + n * 0.01)


# ================= PANEL a =================
txt(8, 437, "a", fs=8, bold=True, ha="left", va="top")
txt(20, 438.2, "HA dataset construction and temporal partitioning",
    fs=7.2, bold=True, ha="left", va="top")

# ---- Vector icons and internal typography of the first two cards ----
# All dimensions are in physical points.
ICON_EDGE = "#38536F"
ICON_PALE = "#D9E5F0"
ICON_CAP = "#EEF4F9"
RULE = "#CCD9E3"
FUNNEL_EDGE = "#356570"
FUNNEL_TEAL = "#56969E"
MUTED_GOLD = "#BE9A62"
RESULT_RULE_Y = 374.8


def database_icon(cx, bottom, width=25.0):
    """Layered storage tiers with curved rims and restrained two-tone shading."""
    tier_h, ellipse_h, pitch = 5.8, 4.6, 9.2
    for i in range(3):
        y = bottom + i * pitch
        left, right = cx - width / 2, cx + width / 2
        # Closed silhouette: straight sides and a curved bottom, drawn as one
        # path so the outline meets the lowest rim.
        verts = [(left, y + tier_h), (left, y),
                 (left, y - ellipse_h / 2), (right, y - ellipse_h / 2), (right, y),
                 (right, y + tier_h), (left, y + tier_h), (left, y + tier_h)]
        codes = [MplPath.MOVETO, MplPath.LINETO,
                 MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                 MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY]
        body = PathPatch(MplPath(verts, codes), facecolor=ICON_PALE,
                         edgecolor="none", zorder=5, joinstyle="round")
        ax.add_patch(body)
        # Curved side faces remain vectors in the SVG export.
        for x0, x1, colour in [(left, left + 2.5, "#EFF5FA"),
                               (right - 6.2, right, "#B7CADC"),
                               (right - 2.0, right, "#9EB7CE")]:
            face = Rectangle((x0, y - 3), x1 - x0, tier_h + 6,
                             facecolor=colour, edgecolor="none", zorder=5.1)
            face.set_clip_path(body)
            ax.add_patch(face)
        ax.add_patch(PathPatch(MplPath(verts, codes), facecolor="none",
                               edgecolor=ICON_EDGE, lw=0.7, zorder=5.3,
                               joinstyle="round"))
        ax.add_patch(Ellipse((cx, y + tier_h), width, ellipse_h,
                             facecolor=ICON_CAP, edgecolor=ICON_EDGE, lw=0.7, zorder=6))
        ax.add_patch(Arc((cx, y + tier_h + 0.1), width - 3.0, ellipse_h - 1.4,
                         theta1=18, theta2=160, color="white", lw=0.65, zorder=6.2))
        # Record slots and a small status indicator add detail without labels.
        for offset, length in [(-7.0, 4.4), (-1.0, 3.1)]:
            ax.plot([cx + offset, cx + offset + length], [y + 1.7, y + 1.7],
                    color="#7494B1", lw=0.65, solid_capstyle="round", zorder=7)
        ax.add_patch(Circle((cx + 6.8, y + 1.7), 0.6,
                            facecolor=FUNNEL_TEAL if i != 1 else MUTED_GOLD,
                            edgecolor="white", lw=0.15, zorder=7))


def filtering_icon(cx, bottom, width=27.0):
    """Curved funnel walls, a double rim and a subtly hatched filter plane."""
    top = bottom + 22
    half = width / 2
    neck = 3.1
    verts = [(cx - half, top), (cx + half, top),
             (cx + 11, top - 4), (cx + neck, bottom + 12.5), (cx + neck, bottom + 10.3),
             (cx + neck, bottom + 3.5),
             (cx + neck, bottom + 2.9), (cx - neck, bottom + 2.9), (cx - neck, bottom + 3.5),
             (cx - neck, bottom + 10.3),
             (cx - neck, bottom + 12.5), (cx - 11, top - 4), (cx - half, top),
             (cx - half, top)]
    codes = [MplPath.MOVETO, MplPath.LINETO,
             MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.LINETO,
             MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.LINETO,
             MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY]
    silhouette = MplPath(verts, codes)
    body = PathPatch(silhouette, facecolor="#DCECEA", edgecolor="none", zorder=5)
    ax.add_patch(body)
    # Faceted translucency: a light face on the left and a deeper right wall.
    for points, colour in [
        ([(cx - half, top), (cx - 4.5, top), (cx - 1.4, bottom + 3),
          (cx - neck, bottom + 3), (cx - neck, bottom + 10.3)], "#F2F8F6"),
        ([(cx + 5.5, top), (cx + half, top), (cx + neck, bottom + 10.3),
          (cx + neck, bottom + 3), (cx + 1.2, bottom + 3)], "#A9CBCB"),
    ]:
        facet = Polygon(points, facecolor=colour, edgecolor="none", zorder=5.1)
        facet.set_clip_path(body)
        ax.add_patch(facet)
    # A filter plane inside the bowl supplies a second visual layer.
    plane_y = bottom + 15.0
    ax.add_patch(Ellipse((cx, plane_y), 13.9, 2.5, facecolor="#E8DCC6",
                         edgecolor=MUTED_GOLD, lw=0.45, zorder=5.3))
    for dx in (-4.5, -1.5, 1.5, 4.5):
        ax.plot([cx + dx - 0.6, cx + dx + 0.6], [plane_y + 0.5, plane_y - 0.5],
                color="#BAA078", lw=0.35, zorder=5.4)
    ax.add_patch(PathPatch(silhouette, facecolor="none", edgecolor=FUNNEL_EDGE,
                           lw=0.7, zorder=5.6, joinstyle="round"))
    ax.add_patch(Ellipse((cx, top), width, 4.6, facecolor="#B5CFD1",
                         edgecolor=FUNNEL_EDGE, lw=0.7, zorder=6))
    ax.add_patch(Ellipse((cx, top + 0.15), width - 2.4, 2.8, facecolor="#F5F9F8",
                         edgecolor="#82ADB2", lw=0.4, zorder=6.1))
    ax.add_patch(Arc((cx, top + 0.2), width - 1.2, 3.8, theta1=15, theta2=165,
                     color="white", lw=0.65, zorder=6.2))
    ax.add_patch(Arc((cx, bottom + 3.6), neck * 2, 1.2, theta1=180, theta2=360,
                     color=FUNNEL_TEAL, lw=0.55, zorder=6))
    for dx, dy, colour, radius in [(-8, 29.4, "#7C96B5", 1.0),
                                  (0, 30.5, "#6787AB", 1.15),
                                  (8, 29.4, MUTED_GOLD, 1.0),
                                  (-4, 25.3, FUNNEL_TEAL, 1.05),
                                  (4, 25.3, "#92B5B6", 1.05)]:
        ax.add_patch(Circle((cx + dx, bottom + dy), radius,
                            facecolor=colour, edgecolor=ICON_EDGE, lw=0.18, zorder=7))
        ax.add_patch(Circle((cx + dx - 0.27, bottom + dy + 0.3), radius * 0.28,
                            facecolor="white", alpha=0.7, edgecolor="none", zorder=7.1))
    output_y = bottom - 0.7
    assert abs(output_y - RESULT_RULE_Y) < 1e-9, "Output sphere must align with the result rule"
    ax.add_patch(Circle((cx, output_y), 1.25, facecolor=FUNNEL_TEAL,
                        edgecolor=FUNNEL_EDGE, lw=0.3, zorder=7))
    ax.add_patch(Circle((cx - 0.3, output_y + 0.35), 0.35,
                        facecolor="#E4F1ED", edgecolor="none", zorder=7.1))


r1y, r1h = 368, 50
a1x, a1w = 26, 140
a2x, a2w = 206, 140
top_card_texts = []


def top_txt(*args, **kwargs):
    artist = txt(*args, **kwargs)
    top_card_texts.append(artist)
    return artist


# Shared column grid: 8 pt outer padding; 28 pt icon; 9 pt gutter;
# approximately 25:75 icon/text allocation across the usable content width.
for card_x in (a1x, a2x):
    dashbox(card_x - 8, r1y - 6, 156, 64)

top_txt(96, 417, "GISAID hemagglutinin (HA) data", fs=6.4, bold=True)
top_txt(276, 417, "Quality control & filtering", fs=6.4, bold=True)
arrow(a1x + a1w + 10, r1y + 24, a2x - 10, r1y + 24, lw=1.5, ms=6)

database_icon(44, 375.2)
filtering_icon(224, RESULT_RULE_Y + 0.7)
lx1, lx2 = 67, 247
for y, label in ((402, "Influenza A HA protein sequences"),
                 (394, "Host, subtype and collection year"),
                 (386, "Metadata records: 633,694")):
    top_txt(lx1, y, label, fs=5.25, ha="left", color=GREY)

# Matching rules and result baselines establish a clear hierarchy in both cards.
for x in (lx1, lx2):
    ax.plot([x, x + 98], [RESULT_RULE_Y, RESULT_RULE_Y], color=RULE, lw=0.45, zorder=4)
top_txt(lx1, 369.0, "HA sequences: 609,423", fs=6.1, bold=True, ha="left")

# QC rules and stage counts, in pipeline order.
for qc_y, qc_label in (
    (406.5, "Remove gaps and terminal stops"),
    (400.8, "Internal stops: keep longest (270,067)"),
    (395.1, "400–600 amino acids; ≤1 X residue"),
    (389.4, "347,968 pass QC and metadata matching"),
    (383.7, "Exact deduplication; human/swine/avian"),
    (378, "Known, non-mixed subtypes; 2009–2026"),
):
    top_txt(lx2, qc_y, qc_label, fs=5.0, ha="left", color=GREY)
top_txt(lx2, 369.0, "N = 115,899", fs=6.1, bold=True, ha="left")

# ---- Bracket from the summary to the two temporal domains ----
# QC output enters the split node, then the source and target cards; connectors end at card centres.
qc_center = a2x + a2w / 2
ax.plot([qc_center, qc_center, 186, 186], [r1y - 6, 353, 353, 348],
        color=INK, lw=1.25, zorder=5, solid_capstyle="round")
ax.plot([96, 276], [348, 348], color=INK, lw=1.25, zorder=5)
for domain_center in (96, 276):
    arrow(domain_center, 348, domain_center, 338, lw=1.25, ms=6)
txt(186, 342, "Temporal split and host-stratified sampling", fs=5.8, bold=True, color=GREY)

# ---- Domain cards ----
cardy, cardh, cardw = 250, 86, 156
cards = [
    (18, "Source domain · 2009–2021", True, "n = 6,800",
     [(HUMAN, "human", "2,400", "35.3%"), (SWINE, "swine", "2,400", "35.3%"),
      (AVIAN, "avian", "2,000", "29.4%")], SRC_TINT,
     "Sampling stratified by host"),
    (198, "Target domain · 2022–2026", False, "n = 12,200",
     [(HUMAN, "human", "5,800", "47.5%"), (SWINE, "swine", "3,400", "27.9%"),
      (AVIAN, "avian", "3,000", "24.6%")], TGT_TINT,
     "Sequences used for domain adaptation\nHost labels used for performance evaluation"),
]
# ---- Host pictograms and percentage bars ----
from matplotlib.colors import to_rgb


def pale(colour, strength=0.12):
    return tuple(1.0 - strength * (1.0 - c) for c in to_rgb(colour))


def host_pictogram(cx, cy, name, colour):
    """Vector host symbols drawn in equal-size, lightly tinted fields."""
    chip(cx - 8.4, cy - 5.0, 16.8, 10.0, fill=pale(colour, 0.13), rs=2.1, z=4)
    def line(xs, ys, lw=0.55):
        ax.plot([cx + x for x in xs], [cy + y for y in ys], color=colour,
                lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=7)
    def shape(points, fill=colour, edge="none", lw=0.5):
        p = Polygon([(cx + x, cy + y) for x, y in points], closed=True,
                    facecolor=fill, edgecolor=edge, lw=lw, joinstyle="round", zorder=6)
        ax.add_patch(p)
    if name == "human":
        ax.add_patch(Circle((cx, cy + 2.45), 1.35, facecolor=colour,
                            edgecolor="none", zorder=6))
        verts = [(-3.7, -3.6), (-3.5, -0.1), (-2.0, 0.5), (0, 0.5),
                 (2.0, 0.5), (3.5, -0.1), (3.7, -3.6), (-3.7, -3.6)]
        codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                 MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MplPath([(cx+x, cy+y) for x,y in verts], codes),
                               facecolor=colour, edgecolor="none", zorder=6))
        line([-1.9, -1.9], [-1.7, -3.4], lw=0.45)
    elif name == "swine":
        # Continuous anatomical silhouette: rounded rump/back, tapering head,
        # softly rounded snout, separated legs and a recognisable curled tail.
        commands = [
            (MplPath.MOVETO, (-5.0, 0.8)),
            (MplPath.CURVE4, (-5.1, 2.9)), (MplPath.CURVE4, (-3.4, 3.15)), (MplPath.CURVE4, (-1.3, 3.15)),
            (MplPath.CURVE4, (0.0, 3.15)), (MplPath.CURVE4, (1.0, 2.95)), (MplPath.CURVE4, (1.8, 2.5)),
            (MplPath.LINETO, (2.15, 4.0)),
            (MplPath.CURVE4, (2.9, 3.95)), (MplPath.CURVE4, (3.6, 3.3)), (MplPath.CURVE4, (3.4, 2.65)),
            (MplPath.CURVE4, (3.9, 2.25)), (MplPath.CURVE4, (4.25, 1.7)), (MplPath.CURVE4, (4.5, 1.3)),
            (MplPath.LINETO, (5.65, 1.15)),
            (MplPath.CURVE4, (6.1, 1.1)), (MplPath.CURVE4, (6.0, -0.65)), (MplPath.CURVE4, (5.55, -0.7)),
            (MplPath.LINETO, (4.35, -0.8)),
            (MplPath.CURVE4, (3.95, -1.4)), (MplPath.CURVE4, (3.3, -1.85)), (MplPath.CURVE4, (2.8, -1.9)),
            (MplPath.LINETO, (2.5, -3.65)), (MplPath.LINETO, (1.15, -3.65)), (MplPath.LINETO, (1.1, -2.2)),
            (MplPath.CURVE4, (-0.2, -2.55)), (MplPath.CURVE4, (-1.5, -2.5)), (MplPath.CURVE4, (-2.4, -2.1)),
            (MplPath.LINETO, (-2.85, -3.65)), (MplPath.LINETO, (-4.1, -3.65)), (MplPath.LINETO, (-4.0, -1.8)),
            (MplPath.CURVE4, (-4.8, -1.3)), (MplPath.CURVE4, (-5.1, -0.35)), (MplPath.CURVE4, (-5.0, 0.8)),
            (MplPath.CLOSEPOLY, (-5.0, 0.8)),
        ]
        # Far legs give a four-legged stance while keeping the silhouette clean.
        far_colour = pale(colour, 0.62)
        shape([(-2.9, -1.45), (-1.7, -1.5), (-1.65, -3.35), (-2.7, -3.35)], fill=far_colour)
        shape([(2.45, -1.3), (3.45, -1.2), (3.4, -3.35), (2.45, -3.35)], fill=far_colour)
        tail_verts = [(-4.65, 1.25), (-6.7, 0.8), (-6.7, 3.1), (-5.85, 3.05),
                      (-4.9, 3.0), (-5.15, 1.65), (-5.9, 2.05)]
        tail_codes = [MplPath.MOVETO] + [MplPath.CURVE4] * 6
        ax.add_patch(PathPatch(MplPath([(cx+x, cy+y) for x,y in tail_verts], tail_codes),
                               facecolor="none", edgecolor=colour, lw=0.6,
                               capstyle="round", zorder=6))
        ax.add_patch(PathPatch(MplPath([(cx+x, cy+y) for _,(x,y) in commands],
                                      [code for code,_ in commands]),
                               facecolor=colour, edgecolor="none", zorder=6.2))
        # Small negative-space details remain visible in the full-size figure.
        ax.plot([cx + 2.25, cx + 2.75, cx + 3.05],
                [cy + 3.2, cy + 2.7, cy + 2.65], color=pale(colour, 0.12),
                lw=0.4, solid_capstyle="round", zorder=7)
        ax.add_patch(Circle((cx + 3.5, cy + 1.3), 0.28,
                            facecolor="white", edgecolor="none", zorder=7))
        ax.add_patch(Ellipse((cx + 5.55, cy + 0.25), 0.6, 1.45,
                             facecolor=pale(colour, 0.65), edgecolor="none", zorder=7))
        ax.add_patch(Circle((cx + 5.55, cy + 0.4), 0.15,
                            facecolor=colour, edgecolor="none", zorder=8))
    else:
        ax.add_patch(Ellipse((cx - 0.8, cy - 0.25), 7.8, 4.7, angle=-8,
                             facecolor=colour, edgecolor="none", zorder=6))
        shape([(0.9, 0.1), (1.4, 2.5), (3.2, 2.5), (3.6, -0.5)])
        ax.add_patch(Circle((cx + 2.6, cy + 2.35), 1.65,
                            facecolor=colour, edgecolor="none", zorder=6))
        shape([(3.7, 2.7), (5.8, 2.0), (3.7, 1.8)])
        shape([(-3.2, 0.7), (-6.0, 2.1), (-4.9, -0.9)])
        ax.add_patch(Arc((cx - 1.0, cy + 0.2), 4.0, 2.6,
                         theta1=190, theta2=335, color=pale(colour, 0.2), lw=0.55, zorder=7))
        ax.add_patch(Circle((cx + 2.9, cy + 2.8), 0.28,
                            facecolor="white", edgecolor="none", zorder=7))
        for dx in (-1.4, 1.0):
            line([dx, dx, dx + 1.0], [-2.1, -3.7, -3.7], lw=0.55)


def label_status(cx, cy, labelled):
    """Label-tag/check for supervised labels, lock for withheld labels."""
    colour = "#3C5488" if labelled else "#8796A6"
    chip(cx - 5.7, cy - 3.8, 11.4, 7.6, fill=pale(colour, 0.13), rs=1.6, z=4)
    if labelled:
        tag = [(cx - 3.5, cy - 2.3), (cx + 1.2, cy - 2.3),
               (cx + 3.4, cy), (cx + 1.2, cy + 2.3), (cx - 3.5, cy + 2.3)]
        ax.add_patch(Polygon(tag, facecolor="white", edgecolor=colour, lw=0.5, zorder=6))
        ax.plot([cx - 2.1, cx - 0.9, cx + 0.7], [cy, cy - 1.0, cy + 1.0],
                color=colour, lw=0.65, zorder=7, solid_capstyle="round")
    else:
        ax.add_patch(Arc((cx, cy + 0.9), 3.4, 3.8, theta1=0, theta2=180,
                         color=colour, lw=0.6, zorder=6))
        chip(cx - 2.5, cy - 2.3, 5.0, 4.0, fill=colour, rs=0.7, z=7)
        ax.add_patch(Circle((cx, cy - 0.1), 0.38, facecolor="white", edgecolor="none", zorder=8))


domain_texts = []
domain_bars = []
def domain_txt(*args, **kwargs):
    artist = txt(*args, **kwargs)
    domain_texts.append(artist)
    return artist


gate_axes = []
for x0, title, labelled, nline, rows, tint, note in cards:
    chip(x0, cardy, cardw, cardh, fill=tint, z=2)
    dashbox(x0, cardy, cardw, cardh, lw=0.9, z=3)
    gax = fig.add_axes([x0 / W, cardy / H, cardw / W, cardh / H])
    gax.set_xlim(0, 1); gax.set_ylim(0, 1); gax.axis("off")
    gate_axes.append(gax)
    label_status(x0 + 14.0, cardy + cardh - 10, labelled)
    domain_txt(x0 + 25, cardy + cardh - 10,
               "Host labels used for training" if labelled else "Host labels withheld in training",
               fs=5.2, ha="left", color="#3C5488" if labelled else GREY, bold=True)
    domain_txt(x0 + cardw / 2, cardy + cardh - 20, title, fs=6.3, bold=True)
    domain_txt(x0 + cardw / 2, cardy + cardh - 29, nline, fs=5.5, bold=True, color=GREY)
    ax.plot([x0 + 9, x0 + 147], [cardy + 51, cardy + 51], color="#D4DEE7", lw=0.45, zorder=4)
    for i, (col, name, num, pct) in enumerate(rows):
        ry = cardy + 44.5 - 13 * i
        host_pictogram(x0 + 17.5, ry, name, col)
        domain_txt(x0 + 30, ry, name, fs=5.3, ha="left", bold=True)
        domain_txt(x0 + 80, ry, num, fs=5.4, ha="right", bold=True)
        # All six bars use one common 0–100% scale, with an exact zero origin.
        bar_x, bar_w, bar_h = x0 + 89, 34.0, 3.8
        value = float(pct.rstrip("%")) / 100.0
        chip(bar_x, ry - bar_h / 2, bar_w, bar_h, fill=pale(col, 0.16), rs=0.75, z=4)
        bar = Rectangle((bar_x, ry - bar_h / 2), bar_w * value, bar_h,
                        facecolor=col, edgecolor="none", zorder=5)
        ax.add_patch(bar)
        ax.plot([bar_x, bar_x + bar_w * value], [ry + bar_h / 2 - 0.45] * 2,
                color="white", alpha=0.4, lw=0.35, zorder=6)
        domain_bars.append((bar, value, bar_w))
        domain_txt(x0 + 147, ry, pct, fs=5.2, ha="right", color=GREY)
        if i < 2:
            ax.plot([x0 + 29, x0 + 147], [ry - 6.5] * 2,
                    color="#D9E2EA", lw=0.32, zorder=4)
    if "\n" in note:
        for note_index, note_line in enumerate(note.split("\n")):
            domain_txt(x0 + cardw / 2, cardy + 9.5 - 6 * note_index, note_line,
                       fs=5.0, color=GREY, italic=True)
    else:
        domain_txt(x0 + cardw / 2, cardy + 5.0, note, fs=5.0, color=GREY, italic=True)

# ---- Convergence banner ----
for cxx in (96, 276):
    ax.plot([cxx, cxx], [cardy, 244], color=INK, lw=1.25, zorder=5)
ax.plot([96, 276], [244, 244], color=INK, lw=1.25, zorder=5, solid_capstyle="round")
arrow(186, 244, 186, 237.5, lw=1.25, ms=5)
bnx, bny, bnw, bnh = 76, 207.1, 220, 30  # banner box; 0.7 pt below the arrow above
chip(bnx, bny, bnw, bnh, fill=NAVY, z=3, rs=4)
txt(186, bny + 23, "19,000 HA sequences (2009–2026)", fs=6.4, bold=True, color="white")
txt(186, bny + 13, "Source host labels supervise classification training",
    fs=5.2, color="#DCE3EA")
txt(186, bny + 5, "Target sequences support adaptation without using host labels",
    fs=5.2, color="#DCE3EA")

# ================= PANEL b =================
txt(8, 197, "b", fs=8, bold=True, ha="left", va="top")
txt(20, 198.2, "RPMASANLE: residual attention with subdomain adaptation",
    fs=7.2, bold=True, ha="left", va="top")

# Panel b frame groups the network, the optimization, training-objective and evaluation cards.
chip(4, 6, 364, 183, fill="none", edge="#DCE3EA", lw=0.65, z=1, rs=4)
txt(186, 184, "Local maximum mean discrepancy (LMMD) aligns source and target features within each host class",
    fs=5.4, color=TEAL, bold=True)

# Vertical offset for the network diagram, the LMMD boxes and the residual route.
# The teal heading and the training cards below do not use this offset.
NETWORK_OFFSET_Y = -4.0
cy, chh2 = 102 + NETWORK_OFFSET_Y, 48
ix, iw = 8, 46          # input
ex, ew = 62, 62         # ESM-2
px, pw = 132, 52        # projection
ax0, aw = 192, 56       # attention
plus_x = 256.0          # ⊕
bx, bw2 = 270, 54       # bottleneck
clx, clw = 333, 31      # classifier

# input chip: grey fill with sequence letters
chip(ix, cy, iw, chh2, fill=C_GREY, edge=INK, lw=0.7, z=4)
txt(ix + iw / 2, cy + chh2 - 9, "HA protein", fs=5.7, bold=True)
txt(ix + iw / 2, cy + chh2 - 18.5, "MKT LAL SYA", fs=5.0, color=GREY)
txt(ix + iw / 2, cy + chh2 - 25.5, "TCL LAS FLL", fs=5.0, color=GREY)
txt(ix + iw / 2, cy + 8, "400–600 aa", fs=5.0, color=GREY)

# ESM-2: pale blue stack with a padlock icon
stacked(ex, cy, ew - 6, chh2, C_BLUE, n=3)
txt(ex + (ew - 6) / 2, cy + chh2 - 9, "ESM-2 (650M)", fs=6.0, bold=True)
txt(ex + (ew - 6) / 2, cy + chh2 - 17.5, "Frozen encoder", fs=5.0, color=GREY)
# Frozen-encoder lock, centred beside the dimension text.
lock_cx = ex + 13.0
lock_body_y = cy + 5.5
ax.add_patch(Arc((lock_cx, cy + 12.3), 4.8, 6.2,
                 theta1=0, theta2=180, color="#3E5A75", lw=0.75, zorder=7))
lock_body = chip(lock_cx - 3.6, lock_body_y, 7.2, 6.8,
                 fill="#F0F5FA", edge="#3E5A75", lw=0.65, rs=1.35, z=7)
chip(lock_cx + 1.4, lock_body_y + 0.65, 1.35, 5.5,
     fill="#D0DDE9", rs=0.6, z=7.1)
ax.add_patch(Circle((lock_cx - 0.2, lock_body_y + 4.1), 0.67,
                    facecolor="#3E5A75", edgecolor="none", zorder=8))
ax.plot([lock_cx - 0.2] * 2, [lock_body_y + 2.05, lock_body_y + 3.65],
        color="#3E5A75", lw=0.65, solid_capstyle="round", zorder=8)
txt(ex + (ew - 6) / 2, cy + 21, "Masked mean pooling", fs=5.0, color=GREY)
dimension_text = txt(ex + 34.0, cy + 10, "1280-d", fs=6.2, bold=True)

# Projection: pale blue-grey chip
chip(px, cy, pw, chh2, fill=C_BLU2, edge=INK, lw=0.7, z=4)
txt(px + pw / 2, cy + chh2 - 9, "Projection", fs=5.9, bold=True)
txt(px + pw / 2, cy + chh2 - 17.5, "Linear · LN · ReLU", fs=5.0, color=GREY)
txt(px + pw / 2, cy + 10, "512-d", fs=6.2, bold=True)

# Attention: warm stack with four head tiles
stacked(ax0, cy, aw - 6, chh2, C_WARM, n=2)
txt(ax0 + (aw - 6) / 2, cy + chh2 - 8, "Multi-head", fs=5.8, bold=True)
txt(ax0 + (aw - 6) / 2, cy + chh2 - 15.5, "1-token attention", fs=5.8, bold=True)
# Four parallel head branches, each represented by one vector tile.
# The tiles show the head structure only; no attention map is drawn.
head_in, head_out = ax0 + 14.0, ax0 + 37.0
head_left, head_width = ax0 + 19.0, 12.0
head_rows = [cy + 12.3 + 4.2 * i for i in range(4)]
head_mid = (head_rows[0] + head_rows[-1]) / 2
head_colours = [HUMAN, SWINE, "#BA9463", AVIAN]
ax.plot([head_in, head_in], [head_rows[0], head_rows[-1]], color="#8A98A6", lw=0.45, zorder=6)
ax.plot([head_out, head_out], [head_rows[0], head_rows[-1]], color="#8A98A6", lw=0.45, zorder=6)
for head_y, head_col in zip(head_rows, head_colours):
    ax.plot([head_in, head_left], [head_y, head_y], color="#8A98A6", lw=0.45, zorder=6)
    ax.plot([head_left + head_width, head_out], [head_y, head_y], color="#8A98A6", lw=0.45, zorder=6)
    chip(head_left, head_y - 1.45, head_width, 2.9,
         fill=pale(head_col, 0.17), edge=head_col, lw=0.4, rs=0.65, z=7)
    chip(head_left + 0.5, head_y - 0.95, 1.4, 1.9,
         fill=head_col, rs=0.3, z=8)
    for dx in (4.3, 7.0, 9.7):
        ax.plot([head_left + dx] * 2, [head_y - 0.75, head_y + 0.75],
                color=head_col, lw=0.4, alpha=0.7, zorder=8)
for start_x, stop_x in ((head_in - 3.0, head_in), (head_out, head_out + 3.0)):
    ax.plot([start_x, stop_x], [head_mid] * 2, color="#7A8C9D", lw=0.65, zorder=6)
for node_x in (head_in - 3.0, head_out + 3.0):
    ax.add_patch(Circle((node_x, head_mid), 0.9, facecolor="#61778D", edgecolor="none", zorder=7))

txt(ax0 + (aw - 6) / 2, cy + 6.5, "4 heads · 512-d", fs=5.2, bold=True)

# Summation node
plus_c = (plus_x, cy + chh2 / 2)
ax.add_patch(Circle(plus_c, 4.6, facecolor="white", edgecolor=RED, lw=1.3, zorder=7))
ax.plot([plus_x - 2.2, plus_x + 2.2], [plus_c[1], plus_c[1]], color=RED, lw=1.2, zorder=8)
ax.plot([plus_x, plus_x], [plus_c[1] - 2.2, plus_c[1] + 2.2], color=RED, lw=1.2, zorder=8)

# Bottleneck: trapezoid, wide on the left and narrow on the right
ax.add_patch(Polygon([(bx, cy), (bx, cy + chh2), (bx + bw2, cy + chh2 - 8), (bx + bw2, cy + 8)],
                     closed=True, facecolor=C_BLU2, edgecolor=INK, lw=0.7, zorder=4))
txt(bx + bw2 / 2 - 3, cy + chh2 - 11, "Bottleneck", fs=5.8, bold=True)
txt(bx + bw2 / 2 - 3, cy + chh2 - 19.5, "Linear·BN·ReLU", fs=5.0, color=GREY)
txt(bx + bw2 / 2 - 3, cy + 21, "Dropout 0.3", fs=5.0, color=GREY)
txt(bx + bw2 / 2 - 3, cy + 13, "256-d", fs=6.2, bold=True)

# Classifier output: three host-coloured chips
labels = [(HUMAN, "human"), (SWINE, "swine"), (AVIAN, "avian")]
for i, (col, name) in enumerate(labels):
    oy = cy + chh2 - 6 - 15 * i
    chip(clx, oy - 4.8, clw, 9.6, fill=col, z=5, rs=2.0)
    txt(clx + clw / 2, oy, name, fs=5.3, bold=True, color="white")

# Arrows between modules in the forward chain
arrow(ix + iw + 1, cy + chh2 / 2, ex - 1, cy + chh2 / 2, lw=1.5)
arrow(ex + ew + 0.5, cy + chh2 / 2, px - 1, cy + chh2 / 2, lw=1.5)
arrow(px + pw + 1, cy + chh2 / 2, ax0 - 1, cy + chh2 / 2, lw=1.5)
arrow(ax0 + aw - 1, plus_c[1], plus_x - 5.0, plus_c[1], lw=1.5)
# Short arrows between the sum node, the bottleneck and the classifier.
# Each short arrow is centred in the gap between two modules.
short_arrow_span = 5.0
left_arrow_cx = (plus_x + 4.6 + 1.3 / 2 + bx) / 2
right_arrow_cx = (bx + bw2 + clx) / 2
left_arrow_start, left_arrow_end = left_arrow_cx - short_arrow_span / 2, left_arrow_cx + short_arrow_span / 2
right_arrow_start, right_arrow_end = right_arrow_cx - short_arrow_span / 2, right_arrow_cx + short_arrow_span / 2
arrow(left_arrow_start, plus_c[1], left_arrow_end, plus_c[1], lw=1.5, ms=8)
arrow(right_arrow_start, cy + chh2 / 2, right_arrow_end, cy + chh2 / 2, lw=1.5, ms=8)

# LMMD loss boxes: the left one aligns the residual-sum features, the right one the bottleneck output.
for lmmd_cx, lmmd_width, lmmd_label in (
    (245, 54, "LMMD · W = 0.3"),
    (305, 54, "LMMD · W = 0.7"),
):
    card_left, card_bottom = lmmd_cx - lmmd_width / 2, 154 + NETWORK_OFFSET_Y
    lmmd_card = chip(card_left, card_bottom, lmmd_width, 25,
                     fill="#FAFCFD", edge="none", z=4, rs=2.5)
    header_band = Rectangle((card_left, card_bottom + 17.4), lmmd_width, 7.6,
                            facecolor="#EAF3F3", edgecolor="none", zorder=4.1)
    header_band.set_clip_path(lmmd_card)
    ax.add_patch(header_band)
    chip(card_left, card_bottom, lmmd_width, 25,
         fill="none", edge="#7FA6AE", lw=0.65, z=4.3, rs=2.5)
    ax.plot([card_left + 3.5, card_left + lmmd_width - 3.5],
            [card_bottom + 17.4] * 2, color="#D5E4E6", lw=0.35, zorder=4.4)
    txt(lmmd_cx, 173.5 + NETWORK_OFFSET_Y, lmmd_label, fs=5.2, color="#3D7881", bold=True)
    bellpair(lmmd_cx, 159.5 + NETWORK_OFFSET_Y, wdt=38, hit=8)
# Dashed lines mark the features used in the loss, not additional network layers.
ax.plot([245, 245, plus_x, plus_x], [154 + NETWORK_OFFSET_Y, 152 + NETWORK_OFFSET_Y, 152 + NETWORK_OFFSET_Y, plus_c[1] + 5.2],
        color=TEAL, lw=0.75, ls=(0, (2, 1.5)), zorder=5)
bottleneck_cx = bx + bw2 / 2 - 3
ax.plot([305, 305, bottleneck_cx, bottleneck_cx], [154 + NETWORK_OFFSET_Y, 152 + NETWORK_OFFSET_Y, 152 + NETWORK_OFFSET_Y, 147.5 + NETWORK_OFFSET_Y],
        color=TEAL, lw=0.75, ls=(0, (2, 1.5)), zorder=5)

# Residual connection: thick red loop below the chain
rx0 = px + pw / 2
# Account for the rounded red cap and the black frame's stroke width.
residual_start_y = cy - 2.5
ax.plot([rx0, rx0], [residual_start_y, cy - 10], color=RED, lw=1.8, zorder=5, solid_capstyle="round")
ax.plot([rx0, plus_x], [cy - 10, cy - 10], color=RED, lw=1.8, zorder=5, solid_capstyle="round")
arrow(plus_x, cy - 10, plus_x, plus_c[1] - 5.2, color=RED, lw=1.8)
txt((rx0 + plus_x) / 2, cy - 16.5, "Residual connection (identity)",
    fs=5.4, color=RED, bold=True)

# ---- Panel b notes: optimization, training objective, model selection and evaluation ----
# Target labels take no part in gradient training or model selection; models are ranked by source training macro-F1.
training_cards = [
    (8, 116, "Optimization", "#F4F6F9", [
        "AdamW · 100 epochs · batch: 32/domain",
        r"Initial learning rate = $10^{-4}$",
        r"Weight decay = $10^{-2}$",
        "Cosine-annealed learning rate",
    ]),
    (132, 112, "Training objective", "#F0F7F7", [
        "Source classification: cross-entropy loss",
        "Predicted target probabilities weight LMMD",
        "Gradually increase LMMD contribution",
        "Target entropy minimization (weight = 0.1)",
    ]),
    (252, 112, "Model selection and evaluation", "#F4F6F9", [
        "Select model by source training macro-F1",
        "Target metric: macro-averaged F1",
        "Five runs with different random seeds",
        "Report mean ± standard deviation",
    ]),
]
for training_x, training_w, training_title, training_tint, training_lines in training_cards:
    chip(training_x, 10, training_w, 52, fill=training_tint,
         edge="#DCE3EA", lw=0.65, z=2, rs=3)
    txt(training_x + training_w / 2, 54.5, training_title,
        fs=5.8, bold=True, color=INK)
    for training_i, training_line in enumerate(training_lines):
        txt(training_x + training_w / 2, 44 - 9 * training_i,
            training_line, fs=5.2, color=GREY)

# ---- Alignment check: equal-width cards in both rows, shared left and right edges ----
for check_x in (18, 198):
    check_ax = fig.add_axes([check_x / W, (r1y - 6) / H, 156 / W, (r1h + 14) / H])
    check_ax.axis("off")
    gate_axes.append(check_ax)
fig.canvas.draw()
# Panel letters share the exact text baseline of their headings.
# Read the heading baseline before setting both artists to baseline alignment.
heading_renderer = fig.canvas.get_renderer()
for panel_letter, heading_text in (
    ("a", "HA dataset construction and temporal partitioning"),
    ("b", "RPMASANLE: residual attention with subdomain adaptation"),
):
    letter_artist = next(t for t in ax.texts if t.get_text() == panel_letter)
    heading_artist = next(t for t in ax.texts if t.get_text() == heading_text)
    bounds = heading_artist.get_window_extent(heading_renderer)
    font = heading_artist.get_fontproperties()
    descent = max(heading_renderer.get_text_width_height_descent(s, font, ismath=False)[2]
                  for s in ("lp", heading_text))
    baseline = ax.transData.inverted().transform((bounds.x0, bounds.y0 + descent))[1]
    for artist in (letter_artist, heading_artist):
        artist.set_verticalalignment("baseline")
        artist.set_y(baseline)
    assert letter_artist.get_position()[1] == heading_artist.get_position()[1]
    print("Panel", panel_letter, "shared baseline:", round(baseline, 3), "pt")
fig.canvas.draw()
ALIGN_JSON = os.path.join(OUT_DIR, "Fig1_merged_dataset_model.alignment.json")
report = require_matplotlib_panel_alignment(
    fig,
    axes=gate_axes,
    panel_ids=["domain_source", "domain_target", "harvest", "qc"],
    row_groups=[{"panels": ["domain_source", "domain_target"]},
                {"panels": ["harvest", "qc"]}],
    column_groups=[{"panels": ["harvest", "domain_source"]},
                   {"panels": ["qc", "domain_target"]}],
    json_out=ALIGN_JSON,
    tolerance_pt=1.5,
    gutter_tolerance_pt=1.5,
)
print("panel alignment:", report.get("status", "ok"), "->", ALIGN_JSON)

# If the output file is locked by a viewer, save under a new name and continue with the other formats.
def save_figure_safely(figure, filename, **save_options):
    import uuid

    try:
        figure.savefig(filename, **save_options)
    except PermissionError:
        base, extension = os.path.splitext(filename)
        filename = base + "_new_" + uuid.uuid4().hex[:8] + extension
        print("File could not be overwritten; saved as:", filename)
        figure.savefig(filename, **save_options)
    return filename


stem = os.path.join(OUT_DIR, "Fig1_merged_dataset_model")
for extension, save_options in (
    ("pdf", {}),
    ("svg", {}),
    ("png", {"dpi": 600}),
    ("tiff", {"dpi": 600}),
):
    saved_path = save_figure_safely(fig, stem + "." + extension, **save_options)
    print("saved:", saved_path)
plt.close(fig)

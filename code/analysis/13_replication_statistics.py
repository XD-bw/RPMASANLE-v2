# -*- coding: utf-8 -*-
"""
Produce the replication-result outputs: labels, the S index table, the statistics and
the figures.

Labels come from the GraphPad Prism raw data (CA07_HA_mutations) when it is available.
A long-table CSV export of the same readings (sheet, series, x, replicate, value) is
accepted as an alternative source and is used automatically when the Prism project is
absent, so the labels can be rebuilt from prism_raw_long.csv alone. Otherwise the
labels are digitised from Figure 1.pdf. They are merged with the S values computed by
12_compute_replication_index.py to give the result table, the full statistics (Spearman, Kendall, permutation,
bootstrap, leave-one-out, Mann-Whitney), statistics.txt, S_figure.png and the LMMD
ablation that rebuilds the same index in different representation spaces.

Outputs: results/labels.csv, S_results.csv, statistics.txt, S_figure.png,
lmmd_ablation.csv, prism_raw_long.csv (archive of the raw readings).

Usage: python 13_replication_statistics.py [--force] [--no-ablation] [--example S185I]
                                           [--labels-csv path/to/prism_raw_long.csv]
"""
import os, re, csv, json, sys, warnings, zipfile
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import fitz
from scipy.stats import spearmanr, kendalltau, mannwhitneyu, pearsonr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (check_inputs, GISAID_CSV, ESM2_DIR, FEAT_DIR, CKPT_DIR, CACHE,
                    RESULTS, FIGURE1_PDF, TIMES, WINDOWS, MUTATIONS, EXCLUDED,
                    NO_GROWTH, NEUTRAL, WT_ACCESSION, ALL_CONFIGS,
                    LABEL_COL, W_ESM2, LABEL_SOURCE, WT_MODE, PRISM_FILE, prism_ok)
N_PERM = N_BOOT = 20000
NAME_FIX = {"LSP8M": "L(SP8)M"}
PUBLISHED = {"A186T": -1.3, "P137S": -0.5, "K142R": 0.5, "K130N": 0.7, "L161I": 0.5,
             "E224A": 1.5, "Q189E": 1.7, "R259K": 1.7, "S185I": 1.5, "S185T": 1.7,
             "V250A": 2.0, "E506D": 1.5, "I418V": 2.0, "L(SP8)M": 1.5}
N_MUT = len(MUTATIONS)
PANEL = [m[0] for m in MUTATIONS]     # 17 variants
# Long-table export of the Prism readings (sheet, series, x, replicate, value). This
# script writes it next to the other replication-index outputs; the copy shipped with
# the repository is used when the pipeline has not produced one yet. A path given on
# the command line (--labels-csv) takes precedence over both.
LABELS_CSV_CANDIDATES = [
    os.path.join(RESULTS, "prism_raw_long.csv"),
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                 "results", "replication_index", "prism_raw_long.csv"),
]
# A0. Reading the GraphPad Prism raw data (a .prism file is a ZIP container; its extracted folder also works)
class PrismProject:
    """Read-only access to a Prism project. A .prism file from Prism 10.1+ is a ZIP that
       holds document.json + data/sheets/* + data/sets/* + data/tables/*/data.csv."""
    def __init__(self, path):
        self.path = path
        if os.path.isdir(path):
            self._dir, self._zip = path, None
            self.names = set()
            for root, _dirs, files in os.walk(path):
                for fn in files:
                    rel = os.path.relpath(os.path.join(root, fn), path)
                    self.names.add(rel.replace("\\", "/"))
        else:
            self._dir, self._zip = None, zipfile.ZipFile(path)
            self.names = {n for n in self._zip.namelist() if not n.endswith("/")}
    def text(self, rel):
        if self._zip is not None:
            return self._zip.read(rel).decode("utf-8-sig")
        with open(os.path.join(self._dir, rel.replace("/", os.sep)),
                  encoding="utf-8-sig") as f:
            return f.read()
def read_prism(path):
    """Read every data table of the Prism project into a long table: sheet, series, x, replicate, value"""
    pr = PrismProject(path)
    doc = json.loads(pr.text("document.json"))
    def set_title(suid):
        rel = f"data/sets/{suid}.json"
        if rel not in pr.names:
            return "?"
        t = json.loads(pr.text(rel)).get("title", {})
        return t.get("string", "?") if isinstance(t, dict) else str(t)
    rows = []
    for suid in doc["sheets"]["data"]:
        sj = json.loads(pr.text(f"data/sheets/{suid}/sheet.json"))
        ti = sj.get("table", {})
        rel = f"data/tables/{ti.get('uid')}/data.csv"
        if rel not in pr.names:
            continue
        reps = int(ti.get("replicatesCount") or 1)
        dsets = [set_title(d) for d in ti.get("dataSets", [])]
        sheet = NAME_FIX.get(sj.get("title", ""), sj.get("title", ""))
        for r in csv.reader(pr.text(rel).strip().splitlines()):
            if not r or not r[0].strip():
                continue
            x = float(r[0])
            for di, ds in enumerate(dsets):
                series = "wt" if ds.strip().lower() == "wt" else NAME_FIX.get(ds, ds)
                for k in range(reps):
                    ci = 1 + di * reps + k
                    if ci < len(r) and r[ci].strip() != "":
                        rows.append({"sheet": sheet, "series": series, "x": x,
                                     "replicate": k + 1, "value": float(r[ci])})
    return pd.DataFrame(rows)
def read_long_table(csv_path):
    """Read a long-format export of the Prism readings: sheet, series, x, replicate, value.

    This is the table read_prism() produces and this script archives as
    prism_raw_long.csv, so either source can feed build_labels() unchanged."""
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    need = {"sheet", "series", "x", "replicate", "value"}
    miss = need - set(df.columns)
    if miss:
        raise SystemExit(f"{csv_path}: missing column(s) {sorted(miss)}; a long-table export "
                         f"needs sheet, series, x, replicate and value")
    df = df[df["value"].notna()].copy()
    df["sheet"] = df["sheet"].astype(str).map(lambda s: NAME_FIX.get(s.strip(), s.strip()))
    df["series"] = df["series"].astype(str).map(
        lambda s: "wt" if s.strip().lower() == "wt" else NAME_FIX.get(s.strip(), s.strip()))
    df["x"] = df["x"].astype(float)
    df["value"] = df["value"].astype(float)
    return df[["sheet", "series", "x", "replicate", "value"]]
def load_long_table(source):
    """Read the raw readings from a Prism project (.prism / unzipped folder) or a CSV export."""
    source = os.path.abspath(source)
    if os.path.isdir(source) or source.lower().endswith(".prism"):
        return read_prism(source)
    if os.path.isfile(source) and source.lower().endswith(".csv"):
        return read_long_table(source)
    raise SystemExit(f"unrecognised label source (expected a .prism project, an unzipped Prism "
                     f"folder or a long-table CSV): {source}")
def build_labels(source, wt_mode="unified", published=None, verbose=True):
    """Build the labels from the raw growth-curve readings (columns of labels.csv)"""
    long = load_long_table(source)
    sheets = sorted(long.sheet.unique())
    wt = long[long.series.str.lower() == "wt"]
    # ---- identify how many distinct WT curves (experimental batches) there are ----
    fp = {}
    for sh, g in wt.groupby("sheet"):
        fp[sh] = tuple(round(g[g.x == t].value.mean(), 4) for t in TIMES)
    uniq = {}
    for sh, s in fp.items():
        uniq.setdefault(s, []).append(sh)
    ordered = sorted(uniq.items(), key=lambda kv: -kv[0][2])       # sort by 24h titre, highest first
    batch_of = {}
    for i, (_s, shs) in enumerate(ordered, 1):
        for sh in shs:
            batch_of[sh] = f"WT-{chr(64 + i)}"                      # WT-A, WT-B, ...
    if verbose:
        print(f"    {len(sheets)} mutations in total, {len(uniq)} distinct WT curves identified:")
        for i, (s, shs) in enumerate(ordered, 1):
            print(f"      WT-{chr(64+i)}: 24h={s[2]:.3f} 72h={s[4]:.3f}"
                  f"  -> {len(shs)} mutations {shs}")
    # ---- unified WT baseline (merge all wt replicates) ----
    uni = {t: float(wt[wt.x == t].value.mean()) for t in TIMES}
    if verbose:
        print("      unified WT baseline: " + ", ".join(f"{t}h={uni[t]:.3f}" for t in TIMES))
    recs = []
    for sh in sheets:
        g = long[long.sheet == sh]
        m = g[g.series.str.lower() != "wt"]
        w = g[g.series.str.lower() == "wt"]
        rec = {"Mutation": sh,
               "panel": ("supplement" if sh in NEUTRAL else "figure"),
               "wt_curve": batch_of.get(sh, "?"), "wt_used": wt_mode}
        for t in TIMES:
            mv = m[m.x == t].value
            wv = w[w.x == t].value
            rec[f"mut_{t}h"] = float(mv.mean())
            rec[f"wt_{t}h"] = float(wv.mean()) if wt_mode == "own" else float(uni[t])
            rec[f"d{t}"] = rec[f"mut_{t}h"] - rec[f"wt_{t}h"]
            rec[f"mut_sd_{t}h"] = float(mv.std(ddof=1)) if len(mv) > 1 else np.nan
            rec[f"wt_sd_{t}h"] = float(wv.std(ddof=1)) if len(wv) > 1 else np.nan
        rec["sd48"] = rec["mut_sd_48h"]
        recs.append(rec)
    L = pd.DataFrame(recs)
    L["d_mean_24_72"] = L[["d24", "d48", "d72"]].mean(1)
    L["d_auc"] = L[[f"d{t}" for t in TIMES]].mean(1)
    if published is not None:
        L["published"] = L["Mutation"].map(published)
        L.loc[L.Mutation.isin(NEUTRAL), "published"] = 0.0
    info = {"n_sheets": len(sheets), "n_wt_curves": len(uniq),
            "batches": {f"WT-{chr(64+i)}": sorted(shs) for i, (_s, shs) in enumerate(ordered, 1)},
            "unified_wt": uni, "wt_mode": wt_mode}
    return L, info
# A. Extracting labels from Figure 1.pdf (only used when LABEL_SOURCE = "figure" or Prism is unavailable)
def read_page(pdf_path):
    page = fitz.open(pdf_path)[0]
    drawings = page.get_drawings()
    spans = []
    for b in page.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        for line in b["lines"]:
            for s in line["spans"]:
                t = s["text"].strip()
                if t:
                    spans.append({"text": t, "x0": s["bbox"][0], "x1": s["bbox"][2],
                                  "cy": (s["bbox"][1] + s["bbox"][3]) / 2})
    curves = []
    for g in drawings:                       # a curve = a 5-vertex polyline, width 1.44, first segment degenerate
        it = g["items"]
        if g.get("type") != "s" or len(it) != 5 or any(i[0] != "l" for i in it):
            continue
        if abs((g.get("width") or 0) - 1.44) > 0.01:
            continue
        pts = [it[0][1]] + [it[k][2] for k in range(1, 5)]
        if pts[0] != it[0][2] or max(p.x for p in pts) - min(p.x for p in pts) < 40:
            continue
        curves.append({"color": tuple(round(v, 2) for v in g["color"]), "pts": pts})
    yaxes = []
    for g in drawings:                       # a y axis = an object that contains a vertical line longer than 80 pt
        it = g["items"]
        if g.get("type") != "s" or abs((g.get("width") or 0) - 1.44) > 0.01:
            continue
        if any(i[0] != "l" for i in it):
            continue
        vert = [i for i in it if abs(i[1].x - i[2].x) < 1e-6 and abs(i[1].y - i[2].y) > 80]
        if not vert:
            continue
        v = vert[0]
        ticks = sorted({round(i[1].y, 2) for i in it
                        if abs(i[1].y - i[2].y) < 1e-6 and 4 < abs(i[1].x - i[2].x) < 9})
        yaxes.append({"x": v[1].x, "y0": min(v[1].y, v[2].y), "y1": max(v[1].y, v[2].y),
                      "ticks": ticks})
    return drawings, spans, curves, yaxes
def colour_of(c):
    return "red" if (c[0] > 0.5 and c[1] < 0.5) else "black"      # red = wt, black = mutant
def group_panels(curves):
    used = [False] * len(curves); panels = []
    for i, c in enumerate(curves):
        if used[i]:
            continue
        xs_i = np.array([round(p.x, 1) for p in c["pts"]])
        yc = np.mean([p.y for p in c["pts"]])
        grp = [i]; used[i] = True
        for j in range(i + 1, len(curves)):
            if used[j]:
                continue
            xs_j = np.array([round(p.x, 1) for p in curves[j]["pts"]])
            if np.allclose(xs_i, xs_j, atol=1.0) and \
               abs(np.mean([p.y for p in curves[j]["pts"]]) - yc) < 60:
                grp.append(j); used[j] = True
        if len(grp) == 2:
            panels.append(grp)
    return panels
MUT_RE = re.compile(r"^(?:[A-Z]{1,3}\d{1,3}[A-Z]{1,3}|LSP8M|L\(SP8\)M|wt)$", re.I)
def calibrate_panel(panel, curves, yaxes, spans, drawings):
    cs = [curves[k] for k in panel]
    xs = np.array([p.x for p in cs[0]["pts"]])
    ymin = min(p.y for c in cs for p in c["pts"])
    ymax = max(p.y for c in cs for p in c["pts"])
    cand = [a for a in yaxes if xs.min() - 65 <= a["x"] <= xs.min() - 3
            and min(a["y1"], ymax) - max(a["y0"], ymin) > 0.5 * (ymax - ymin)]
    if not cand:
        return None
    ax = min(cand, key=lambda a: abs(a["x"] - (xs.min() - 27)))
    labs = [s for s in spans if re.fullmatch(r"-?\d+", s["text"])
            and ax["x"] - 14 <= s["x1"] <= ax["x"] - 3
            and ax["y0"] - 6 <= s["cy"] <= ax["y1"] + 4]
    pairs = set()
    for s in labs:
        t = min(ax["ticks"], key=lambda t: abs(t - s["cy"]))
        if abs(t - s["cy"]) <= 5.0:
            pairs.add((t, int(s["text"])))
    pairs = sorted(pairs)
    if len(pairs) < 3:
        return None
    coef = np.polyfit([p[0] for p in pairs], [p[1] for p in pairs], 1)
    resid = float(np.max(np.abs(np.polyval(coef, [p[0] for p in pairs]) -
                                [p[1] for p in pairs])))
    to_val = lambda y: coef[0] * y + coef[1]
    x0p, x1p = xs.min(), xs.max()
    names = sorted([s for s in spans if MUT_RE.match(s["text"])
                    and x0p - 25 <= s["x0"] <= x1p
                    and ymin - 45 <= s["cy"] <= ymin + 45], key=lambda s: s["cy"])
    mut = next((s["text"] for s in names if s["text"].lower() != "wt"), None)
    def sd_at(color, x):
        seg = []
        for g in drawings:
            it = g["items"]
            if g.get("type") != "s" or len(it) != 1 or it[0][0] != "l":
                continue
            if abs((g.get("width") or 0) - 0.72) > 0.01:
                continue
            if tuple(round(v, 2) for v in g["color"]) != color:
                continue
            p1, p2 = it[0][1], it[0][2]
            if abs(p1.x - p2.x) < 1e-6 and abs(p1.x - x) < 0.6 \
                    and ax["y0"] - 5 <= p1.y <= ax["y1"] + 5 \
                    and ax["y0"] - 5 <= p2.y <= ax["y1"] + 5:
                seg += [p1.y, p2.y]
        return abs(to_val(min(seg)) - to_val(max(seg))) / 2 if seg else np.nan
    return {"mut": mut, "resid": resid, "to_val": to_val, "xs": xs,
            "colors": {colour_of(c["color"]): c for c in cs}, "sd_at": sd_at}
def label_source_of(L):
    """Determine where a labels table actually came from (from its contents, not from the config)"""
    if "wt_used" in L.columns:                 # only the raw-data branches write these columns
        mode = str(L["wt_used"].iloc[0]) if len(L) else "?"
        return f"GraphPad Prism raw data (WT convention = {mode})"
    return "Figure 1.pdf digitised (read from the plot)"
def raw_label_source(labels_csv=None):
    """Where the raw growth-curve readings come from.

    Priority: an explicit --labels-csv (Prism project or long-table CSV), then the Prism
    project named in config.py, then the long-table export written by this pipeline,
    then the copy shipped with the repository. The digitised Figure 1 fallback stays last.
    Returns (kind, path) with kind in {"prism", "csv", None}."""
    if labels_csv:
        path = os.path.abspath(labels_csv)
        if not os.path.exists(path):
            raise SystemExit(f"--labels-csv: no such file or folder: {path}")
        kind = "prism" if (os.path.isdir(path) or path.lower().endswith(".prism")) else "csv"
        return kind, path
    if LABEL_SOURCE == "prism" and prism_ok(PRISM_FILE):
        return "prism", PRISM_FILE
    for cand in LABELS_CSV_CANDIDATES:
        if os.path.isfile(cand):
            return "csv", os.path.normpath(cand)
    return None, None
def stage_labels(force=False, labels_csv=None):
    out_csv = os.path.join(RESULTS, "labels.csv")
    raw_kind, raw_path = raw_label_source(labels_csv)
    if os.path.exists(out_csv) and not force:
        L = pd.read_csv(out_csv)
        L = L[L.Mutation.isin(PANEL)].reset_index(drop=True)
        have_raw = "wt_used" in L.columns        # only the raw-data branches write these columns
        want_raw = raw_kind is not None
        have_mode = str(L["wt_used"].iloc[0]) if have_raw and len(L) else None
        if have_raw != want_raw:                 # the labels on disk and the available source disagree
            print(f"[A] the labels on disk come from [{'raw growth-curve data' if have_raw else 'PDF digitising'}], "
                  f"which does not match the available source [{'raw growth-curve data' if want_raw else 'PDF digitising'}] -> rebuilding automatically")
            force = True
        elif want_raw and have_mode != WT_MODE:  # the WT convention on disk differs from the config
            print(f"[A] WT convention on disk ({have_mode}) differs from the configured one ({WT_MODE}) -> rebuilding automatically")
            force = True
        else:
            print(f"[A] the labels already exist and match the current config, loading them; actual source: {label_source_of(L)}")
            return L
    # ---------- preferred: the GraphPad Prism project, or its long-table CSV export ----------
    if raw_kind is not None:
        what = "the Prism project" if raw_kind == "prism" else "the long-table CSV export"
        print(f"[A] building the labels from {what}: {raw_path}")
        try:
            L, info = build_labels(raw_path, wt_mode=WT_MODE, published=PUBLISHED)
            print(f"      WT convention = {info['wt_mode']}"
                  f" (unified = subtract the same baseline everywhere; own = subtract each batch's own WT)")
            ok = L["published"].notna()
            if ok.any():
                print(f"    correlation with the manually read values (d48) = "
                      f"{pearsonr(L.loc[ok, 'd48'], L.loc[ok, 'published'])[0]:.3f}")
            L = L[L.Mutation.isin(PANEL)].reset_index(drop=True)
            L.to_csv(out_csv, index=False, encoding="utf-8-sig")
            print(f"    [saved] {out_csv}")
            if raw_kind == "prism":            # archive the readings so they can be traced back
                try:
                    raw = read_prism(raw_path)
                    raw.to_csv(os.path.join(RESULTS, "prism_raw_long.csv"),
                               index=False, encoding="utf-8-sig")
                    print(f"    [saved] {os.path.join(RESULTS, 'prism_raw_long.csv')}")
                except Exception:
                    pass
            return L
        except Exception as e:
            print(f"    {what} read failed ({e}), falling back to digitising the PDF")
    # ---------- fallback: digitise Figure 1.pdf ----------
    print("[A] extracting the growth curves from Figure 1.pdf (falling back to digitising)")
    drawings, spans, curves, yaxes = read_page(FIGURE1_PDF)
    panels = group_panels(curves)
    print(f"    found {len(curves)} curves -> {len(panels)} panels")
    recs = []
    for panel in panels:
        info = calibrate_panel(panel, curves, yaxes, spans, drawings)
        if info is None:
            continue
        rec = {"Mutation": NAME_FIX.get(info["mut"], info["mut"]), "calib_resid": info["resid"]}
        for col, c in info["colors"].items():
            ys = [p.y for p in c["pts"]]
            for i, t in enumerate(TIMES):
                rec[f"{col}_{t}h"] = float(info["to_val"](ys[i]))
                rec[f"{col}_{t}h_sd"] = float(info["sd_at"](c["color"], info["xs"][i]))
        recs.append(rec)
    D = pd.DataFrame(recs).sort_values("Mutation").reset_index(drop=True)
    print(f"    max y-axis calibration residual = {D['calib_resid'].max():.6f} log units")
    WT_AVG = {t: float(D[f"red_{t}h"].mean()) for t in TIMES}
    print("    unified WT (mean of the 14 wt curves at each time point): "
          + ", ".join(f"{t}h={WT_AVG[t]:.3f}" for t in TIMES))
    rows = []
    for _, r in D.iterrows():
        rec = {"Mutation": r["Mutation"]}
        for t in TIMES:
            rec[f"mut_{t}h"] = r[f"black_{t}h"]
            rec[f"wt_{t}h"] = WT_AVG[t]
            rec[f"d{t}"] = r[f"black_{t}h"] - WT_AVG[t]
        rec["sd48"] = r["black_48h_sd"]
        rows.append(rec)
    L = pd.DataFrame(rows)
    for m in NEUTRAL:                    # not in Figure 1; recorded as 0 as in the manuscript
        rec = {"Mutation": m}
        for t in TIMES:
            rec[f"mut_{t}h"] = WT_AVG[t]; rec[f"wt_{t}h"] = WT_AVG[t]; rec[f"d{t}"] = 0.0
        rec["sd48"] = np.nan
        L = pd.concat([L, pd.DataFrame([rec])], ignore_index=True)
    L["d_mean_24_72"] = L[["d24", "d48", "d72"]].mean(1)
    L["d_auc"] = L[[f"d{t}" for t in TIMES]].mean(1)
    L["published"] = L["Mutation"].map(PUBLISHED)
    L.loc[L.Mutation.isin(NEUTRAL), "published"] = 0.0
    L = L[L.Mutation.isin(PANEL)].reset_index(drop=True)
    ok = L["published"].notna()
    print(f"    correlation with the manually read values = {pearsonr(L.loc[ok, 'd48'], L.loc[ok, 'published'])[0]:.3f}")
    L.to_csv(out_csv, index=False, encoding="utf-8-sig")
    D.to_csv(os.path.join(RESULTS, "figure1_panels_raw.csv"),
             index=False, encoding="utf-8-sig")
    return L
# B. Result table, statistics and figure
def stage_statistics(lab):
    print("\n[B] Result table and statistics")
    sig = pd.read_csv(os.path.join(RESULTS, "S_signals.csv"))
    #  S_signals has 17 variants, including N156K, which has no Δ. The result table keeps a
    #   row for N156K (S and ranks complete, Δ shown as a dash), while the correlation, the
    #   tests and the strong-enhancement group use only the 16 variants that have a Δ
    #   (consistent with n = 16 in the paper).
    M = sig.merge(lab, on="Mutation", how="left")
    has_y = M[LABEL_COL].notna()
    Ms = M[has_y].reset_index(drop=True)
    y = Ms[LABEL_COL].values.astype(float)
    S = Ms["S"].values.astype(float)
    is14 = (~Ms.Mutation.isin(NEUTRAL)).values
    src = label_source_of(lab)          # judged from the actual contents of labels, not the config
    rho, p = spearmanr(S, y); tau, _ = kendalltau(S, y)
    rng = np.random.default_rng(1)
    perm = np.array([spearmanr(S, rng.permutation(y))[0] for _ in range(N_PERM)])
    boot = np.array([spearmanr(S[i], y[i])[0]
                     for i in (rng.integers(0, len(y), len(y)) for _ in range(N_BOOT))])
    boot = boot[np.isfinite(boot)]
    loo = np.array([spearmanr(np.delete(S, i), np.delete(y, i))[0] for i in range(len(y))])
    strong = y >= 1.0
    mwu = mannwhitneyu(S[strong], S[~strong], alternative="greater")[1]
    rho14, p14 = spearmanr(S[is14], y[is14]); tau14, _ = kendalltau(S[is14], y[is14])
    lines = []
    add = lambda s="": (print(s), lines.append(s))
    add("=" * 92)
    add(f"Single-point replication index  S = S1 + S2 + {W_ESM2:g}·S3")
    add("  S1 = displacement projection along the non-human -> human direction in the "
        "bottleneck representation (mean over 4 variants)")
    add("  S2 = displacement projection along the LDA human-vs-rest direction in the "
        "attention representation (mean over 2 variants)")
    add("  S3 = representation perturbation of the substitution in the local windows "
        "(±7/±15/±30; mean over the three windows)")
    add(f"  each component is standardised by its own background SD and then summed "
        f"(1 : 1 : {W_ESM2:g}); all standardisation parameters come from 400 random background mutations")
    add("=" * 92)
    add(f"  label = {LABEL_COL} (mean of Δ over 24/48/72 h); n = {len(y)}")
    add(f"  the index covers {len(M)} variants (including {', '.join(NO_GROWTH)}, "
        f"which could not be rescued and have no Δ), and the statistics use the {len(y)} that have a Δ")
    add(f"  label source = {src}")
    if "wt_curve" in Ms.columns:
        bc = Ms.groupby("wt_curve")["Mutation"].apply(list)
        add("  WT curve used by each mutation: " + "; ".join(f"{k} -> {v}" for k, v in bc.items()))
    add("")
    add(f"  Spearman rho            = {rho:+.4f}   analytic p = {p:.6f}")
    add(f"  Kendall tau_b           = {tau:+.4f}")
    add(f"  permutation test p ({N_PERM}) = {(np.abs(perm) >= abs(rho)).mean():.6f}")
    add(f"  Bootstrap 95% CI        = [{np.percentile(boot,2.5):+.3f}, {np.percentile(boot,97.5):+.3f}]")
    add(f"  Leave-one-out rho       = {loo.mean():+.3f}  [{loo.min():+.3f}, {loo.max():+.3f}]")
    add(f"  strong group (Δ≥1.0, n={strong.sum()}) mean S = {S[strong].mean():+.3f}")
    add(f"  remaining    (n={(~strong).sum()}) mean S = {S[~strong].mean():+.3f}")
    add(f"  Mann-Whitney U test p   = {mwu:.6f}")
    add("")
    add(f"  -- only the {is14.sum()} mutations of the Figure 1 main panel are kept "
        f"(the other 3, K54Q/K308R/N129D, are Prism supplementary data) --")
    add(f"  Spearman rho = {rho14:+.4f}   p = {p14:.6f}   tau_b = {tau14:+.4f}")
    add("")
    add("  -- robustness to the label definition --")
    for col in ["d24", "d48", "d72", LABEL_COL, "d_auc"]:
        yy = Ms[col].values.astype(float)
        add(f"  {col:14s} rho = {spearmanr(S, yy)[0]:+.3f}   tau_b = {kendalltau(S, yy)[0]:+.3f}")
    M["Rank_exp"] = M[LABEL_COL].rank(ascending=False)
    Ms["Rank_exp"] = Ms[LABEL_COL].rank(ascending=False)
    M["dRank"] = (M["Rank_S_rescued"] - M["Rank_exp"]).abs()   # as in the paper: the 16 rescuable variants
    M = M.sort_values("S", ascending=False)
    add("")
    add("=" * 92)
    add(M[["Mutation", "S1_bottleneck", "S2_attention", "S3_context", "S",
           "d24", "d48", "d72", LABEL_COL,
           "Rank_S", "Rank_S_rescued", "Rank_exp", "dRank"]]
        .to_string(index=False, na_rep="—"))
    add("=" * 92)
    add(f"  mean rank deviation |Δrank| = {M['dRank'].mean():.2f}"
        f" (n={int(has_y.sum())}; S ranks are over the 16 rescuable variants, as in the paper table)")
    add(f"  if the S ranks are taken over all {len(M)} variants (including N156K): "
        f"|Δrank| = {(M['Rank_S'] - M['Rank_exp']).abs().mean():.2f}")
    with open(os.path.join(RESULTS, "statistics.txt"), "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines))
    M.to_csv(os.path.join(RESULTS, "S_results.csv"), index=False, encoding="utf-8-sig")
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11.5, 5))
        a = ax[0]
        a.scatter(Ms.Rank_exp, Ms.Rank_S_rescued, s=60, c="#c0392b", zorder=3)
        for _, r in Ms.iterrows():
            a.annotate(r.Mutation, (r.Rank_exp, r.Rank_S_rescued), fontsize=8,
                       xytext=(4, 3), textcoords="offset points")
        a.plot([0, len(Ms) + 1], [0, len(Ms) + 1], "--", c="grey", lw=1)
        a.set_xlabel("experimental rank (mean $\\Delta$ 24/48/72 h)")
        a.set_ylabel("index rank (S, among rescued constructs)")
        a.set_title(f"$\\rho$ = {rho:.3f} (n={len(y)}),  $\\rho$ = {rho14:.3f} (n={is14.sum()})")
        a.invert_xaxis(); a.invert_yaxis(); a.grid(alpha=.3)
        b = ax[1]
        sc = b.scatter(Ms.LMMD_term, Ms.ESM2_term,
                       s=45 + 40 * (Ms[LABEL_COL] - Ms[LABEL_COL].min()),
                       c=Ms[LABEL_COL], cmap="coolwarm", edgecolor="k", zorder=3)
        for _, r in Ms.iterrows():
            b.annotate(r.Mutation, (r.LMMD_term, r.ESM2_term), fontsize=8,
                       xytext=(4, 3), textcoords="offset points")
        for _, r in M[~has_y].iterrows():          # variants without a Δ: open markers
            b.scatter([r.LMMD_term], [r.ESM2_term], s=85, facecolors="none",
                      edgecolors="#333333", linewidths=1.4, zorder=4)
            right = r.LMMD_term > 1.5
            b.annotate(f"{r.Mutation} (not rescuable)", (r.LMMD_term, r.ESM2_term),
                       fontsize=8, color="#333333",
                       xytext=(-10 if right else 4, 9 if right else 3),
                       textcoords="offset points",
                       ha="right" if right else "left",
                       va="bottom" if right else "baseline")
        b.axhline(0, color="grey", lw=.8); b.axvline(0, color="grey", lw=.8)
        b.set_xlabel("domain-adaptation term  (S1 + S2)")
        b.set_ylabel("context term  (S3)")
        b.set_title("component space (colour/size = experimental $\\Delta$)")
        b.grid(alpha=.3)
        plt.colorbar(sc, ax=b, label="mean $\\Delta$ 24/48/72 h")
        plt.tight_layout(); plt.savefig(os.path.join(RESULTS, "S_figure.png"), dpi=300)
        print(f"[saved] {os.path.join(RESULTS, 'S_figure.png')}")
    except Exception as e:
        print("Plotting skipped:", e)
    print(f"[saved] {os.path.join(RESULTS, 'S_results.csv')}")
    print(f"[saved] {os.path.join(RESULTS, 'statistics.txt')}")
# C. LMMD ablation
def stage_ablation(lab):
    print("\n[C] LMMD ablation: the same construction in different representation spaces")
    import torch, torch.nn as nn
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    HUM, SWI, AVI = 0, 1, 2
    class Net(nn.Module):
        def __init__(self, use_residual=True):
            super().__init__()
            self.use_residual = use_residual
            self.input_proj = nn.Sequential(nn.Linear(1280, 512), nn.LayerNorm(512), nn.ReLU())
            self.mha = nn.MultiheadAttention(512, 4, batch_first=True, dropout=0.1)
            self.bottleneck = nn.Sequential(nn.Linear(512, 256), nn.BatchNorm1d(256),
                                            nn.ReLU(), nn.Dropout(0.3))
            self.classifier = nn.Linear(256, 3)
        def forward(self, x):
            p = self.input_proj(x); sq = p.unsqueeze(1)
            a, _ = self.mha(sq, sq, sq); f1 = a.squeeze(1)
            res = f1 + p if self.use_residual else f1
            return f1, self.bottleneck(res)
    E = np.load(os.path.join(CACHE, "cache_esm2.npz"))["E_mean"]
    df = pd.read_csv(GISAID_CSV)
    s_pt = torch.load(os.path.join(FEAT_DIR, "source_features.pt"), map_location="cpu")
    t_pt = torch.load(os.path.join(FEAT_DIR, "target_features.pt"), map_location="cpu")
    y_src, y_tgt = s_pt["labels"].numpy(), t_pt["labels"].numpy()
    bin_all = (np.concatenate([y_src, y_tgt]) == HUM).astype(int)
    #  The correlation uses only the 16 variants with a Δ (N156K could not be rescued and has no Δ)
    keep = [i for i, (nm, *_) in enumerate(MUTATIONS) if nm not in NO_GROWTH]
    sel = [i + 1 for i in keep]
    y = lab.set_index("Mutation").loc[[MUTATIONS[i][0] for i in keep], LABEL_COL].values
    def unit(v): return v / (np.linalg.norm(v) + 1e-12)
    def proj2(As, At, Aq):
        X = np.vstack([As, At]); Y = np.concatenate([y_src, y_tgt])
        u1 = unit(X[Y == HUM].mean(0) - (X[Y == SWI].mean(0) + X[Y == AVI].mean(0)) / 2)
        u2 = unit(LinearDiscriminantAnalysis(n_components=1).fit(X, bin_all).coef_[0])
        out = []
        for u in (u1, u2):
            pr = (Aq - Aq[0]) @ u; bg = pr[N_MUT + 1:]
            out.append((pr - bg.mean()) / bg.std())
        return out
    rows = []
    Xsrc, Xtgt = s_pt["features"].float(), t_pt["features"].float()
    c1, c2 = proj2(Xsrc.numpy(), Xtgt.numpy(), E)
    rows.append(("raw ESM-2 space (no model)", c1, c2))
    for cfg, use_res in ALL_CONFIGS:
        ms = []
        for i in range(5):
            m = Net(use_residual=use_res).to(DEV)
            m.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"trial_{i}_{cfg}.pth"),
                                         map_location=DEV))
            m.eval(); ms.append(m)
        def layers(X):
            X = X.to(DEV); out = {"attn": [], "bot": []}
            with torch.no_grad():
                for m in ms:
                    acc = {"attn": [], "bot": []}
                    for k in range(0, len(X), 4096):
                        a, b = m(X[k:k + 4096])
                        acc["attn"].append(a.cpu()); acc["bot"].append(b.cpu())
                    for key in out:
                        out[key].append(torch.cat(acc[key]))
            return {k: torch.stack(v).mean(0).numpy() for k, v in out.items()}
        Ls = layers(Xsrc); Lt = layers(Xtgt)
        Q = layers(torch.tensor(E, dtype=torch.float32))
        del ms; torch.cuda.empty_cache()
        b1, b2 = proj2(Ls["bot"], Lt["bot"], Q["bot"])
        a1, a2 = proj2(Ls["attn"], Lt["attn"], Q["attn"])
        rows.append((cfg, b1, a2))
    print(f"  {'representation':30s} {'bot.centroid':>13s} {'attention LDA':>14s} {'combined':>9s}")
    print("  " + "-" * 72)
    out = []
    for name, b, a in rows:
        r1 = spearmanr(b[sel], y)[0]; r2 = spearmanr(a[sel], y)[0]
        rc = spearmanr((b + a)[sel], y)[0]
        print(f"  {name:30s} {r1:+13.3f} {r2:+14.3f} {rc:+9.3f}")
        out.append({"representation": name, "bottleneck_centroid": r1,
                    "attention_LDA": r2, "combined": rc})
    pd.DataFrame(out).to_csv(os.path.join(RESULTS, "lmmd_ablation.csv"),
                             index=False, encoding="utf-8-sig")
    print(f"  the 'combined' column is the LMMD term of this index; the two rows with LMMD should be clearly higher than the first three.")
    print(f"[saved] {os.path.join(RESULTS, 'lmmd_ablation.csv')}")
# D. Worked example (optional)
def worked_example(name):
    print("\n" + "=" * 90)
    print(f"[D] Worked example: {name}")
    print("=" * 90)
    df = pd.read_csv(GISAID_CSV)
    WT = df.loc[df.accession == WT_ACCESSION, "sequence"].values[0].upper()
    if name not in [m[0] for m in MUTATIONS]:
        print(f"   Unknown mutation name. Available: {', '.join(m[0] for m in MUTATIONS)}")
        return
    nm, pos, ref, mut = next(m for m in MUTATIONS if m[0] == name)
    p0 = pos - 1
    q = np.load(os.path.join(CACHE, "cache_esm2.npz"))
    l = np.load(os.path.join(CACHE, "cache_lmmd.npz"))
    E, winL2 = q["E_mean"], q["winL2"]
    S1v, S3v = l["S1_variants"], l["S3_variants"]
    bg = slice(N_MUT + 1, None)
    idx = [m[0] for m in MUTATIONS].index(name); qi = idx + 1
    print(f"   WT      ...{WT[p0-12:p0]}[{ref}]{WT[p0+1:p0+13]}...")
    print(f"   mutant  ...{WT[p0-12:p0]}[{mut}]{WT[p0+1:p0+13]}...")
    ew, em = E[0], E[qi]
    cos = float(np.dot(ew, em) / (np.linalg.norm(ew) * np.linalg.norm(em) + 1e-12))
    print(f"\n   1. ESM-2 encoding: WT norm {np.linalg.norm(ew):.3f}, mutant {np.linalg.norm(em):.3f}, "
          f"cosine similarity {cos:.6f}")
    print(f"\n   2. Context component S3")
    zvec = []
    for wi, w in enumerate(WINDOWS):
        v = winL2[:, wi]; mu, sd = v[bg].mean(), v[bg].std()
        z = (v - mu) / sd; zvec.append(z)
        print(f"      ±{w:<2d} window: shift {v[qi]:.4f} | background {mu:.4f}±{sd:.4f} | z = {z[qi]:+.3f}")
    E_raw = np.mean(zvec, axis=0)
    sd3 = E_raw[bg].std()
    S3 = E_raw[qi] / sd3
    print(f"      three-window mean = {E_raw[qi]:+.4f} ÷ background sd {sd3:.4f} -> S3 = {S3:+.4f}")
    print(f"\n   3. Domain-adaptation components S1 / S2")
    for i, tag in enumerate(["RPMASANLE/all subtypes", "RPMASANLE/H1N1 only",
                             "LMMD_only/all subtypes", "LMMD_only/H1N1 only"]):
        print(f"      bottleneck variant {i+1}  {tag:22s} z = {S1v[i][qi]:+.3f}")
    for i, tag in enumerate(["RPMASANLE/all subtypes", "RPMASANLE/H1N1 only",
                             "LMMD_only/all subtypes", "LMMD_only/H1N1 only"]):
        flag = "  <- counted" if i in (0, 2) else "  (not counted)"
        print(f"      attention  variant {i+1}  {tag:22s} z = {S3v[i][qi]:+.3f}{flag}")
    S1r = S1v.mean(0); S2r = S3v[[0, 2]].mean(0)
    sd1, sd2 = S1r[bg].std(), S2r[bg].std()
    S1, S2 = S1r[qi] / sd1, S2r[qi] / sd2
    print(f"      S1 = {S1r[qi]:+.4f} ÷ {sd1:.4f} = {S1:+.4f}")
    print(f"      S2 = {S2r[qi]:+.4f} ÷ {sd2:.4f} = {S2:+.4f}")
    print(f"\n   S = S1 + S2 + {W_ESM2:g}·S3 = {S1:+.4f} + {S2:+.4f} + "
          f"{W_ESM2:g}×({S3:+.4f}) = {S1 + S2 + W_ESM2 * S3:+.4f}")
    rp = os.path.join(RESULTS, "S_results.csv")
    if os.path.exists(rp):
        r = pd.read_csv(rp)
        r = r[r.Mutation == name]
        if len(r):
            r = r.iloc[0]
            if pd.notna(r[LABEL_COL]):
                print(f"   result table: S rank {int(r['Rank_S'])}/{len(pd.read_csv(rp))}"
                      f" (position {int(r['Rank_S_rescued'])} of the 16 rescuable variants), "
                      f"experimental Δ = {r[LABEL_COL]:+.3f}, experimental rank {int(r['Rank_exp'])}")
            else:
                print(f"   result table: S rank {int(r['Rank_S'])}/{len(pd.read_csv(rp))}; "
                      f"this variant could not be rescued, so it has no experimental Δ")
    print("   (S > 0 ≈ this substitution favours replication more than a random single-point substitution)")
def main():
    args = sys.argv[1:]
    labels_csv = None
    if "--labels-csv" in args:                 # explicit raw-data source (Prism project or CSV)
        i = args.index("--labels-csv")
        if i + 1 >= len(args):
            raise SystemExit("--labels-csv needs a file path (a .prism project, an unzipped "
                             "Prism folder or a long-table CSV such as prism_raw_long.csv)")
        labels_csv = args[i + 1]
        args = args[:i] + args[i + 2:]
    if not check_inputs(need_checkpoints=True):
        return
    if not os.path.exists(os.path.join(RESULTS, "S_signals.csv")):
        print("[error] results/S_signals.csv not found - run 12_compute_replication_index.py first")
        return
    lab = stage_labels(force="--force" in args, labels_csv=labels_csv)
    stage_statistics(lab)
    if "--no-ablation" not in args:
        stage_ablation(lab)
    if "--example" in args:
        worked_example(args[args.index("--example") + 1])
    print("\nAll done. Results are in the results\\ directory.")
if __name__ == "__main__":
    main()
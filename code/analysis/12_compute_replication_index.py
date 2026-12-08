# -*- coding: utf-8 -*-
"""
12_compute_replication_index.py - computes the replication-predictability index S.
Index definition (paper Section 5.1):  S = S1 + S2 + W_ESM2 * S3

  S1  bottleneck representation, displacement along the non-human -> human direction
  S2  attention representation, displacement along the LDA human-discriminant direction
  S3  ESM-2 local-window (±7/±15/±30) representation perturbation

Each component is divided by its own background standard deviation (400 random
background mutations, ddof=0) before summing, so W_ESM2 = 1 is the equal-weight sum
used in the paper.

Three cached stages (ESM-2 features, LMMD projections, assembly) write
results/S_signals.csv (17 variants, Table 1) and results/S_signals_all18.csv.
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (check_inputs, GISAID_CSV, ESM2_DIR, FEAT_DIR, CKPT_DIR,
                    CACHE, RESULTS, AA, SEED, N_BACKGROUND, WINDOWS,
                    MUTATIONS, EXCLUDED, NO_GROWTH,
                    WT_ACCESSION, LMMD_CONFIGS, W_ESM2)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HUM, SWI, AVI = 0, 1, 2
N_MUT = len(MUTATIONS)
NAMES = [m[0] for m in MUTATIONS]
# Network structure identical to 03_train_rpmasanle.py (otherwise the weights cannot
# be loaded); the forward pass also returns the attention and bottleneck layers
# that this script uses for its projections.
class FinalMHANet(nn.Module):
    def __init__(self, input_dim=1280, num_classes=3, use_residual=True):
        super().__init__()
        self.use_residual = use_residual
        self.input_proj = nn.Sequential(nn.Linear(input_dim, 512), nn.LayerNorm(512), nn.ReLU())
        self.mha = nn.MultiheadAttention(embed_dim=512, num_heads=4, batch_first=True, dropout=0.1)
        self.bottleneck = nn.Sequential(nn.Linear(512, 256), nn.BatchNorm1d(256),
                                        nn.ReLU(), nn.Dropout(0.3))
        self.classifier = nn.Linear(256, num_classes)
    def forward(self, x):
        proj = self.input_proj(x)
        sq = proj.unsqueeze(1)
        attn, _ = self.mha(sq, sq, sq)
        f1 = attn.squeeze(1)
        res = f1 + proj if self.use_residual else f1
        return f1, self.bottleneck(res)          # (attention 512, bottleneck 256)
def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)
def load_models(cfg, use_res):
    ms = []
    for i in range(5):
        m = FinalMHANet(use_residual=use_res).to(DEV)
        m.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"trial_{i}_{cfg}.pth"),
                                     map_location=DEV))
        m.eval(); ms.append(m)
    return ms
# Stage 1: ESM-2 features
def stage1_esm2(df, WT):
    cache = os.path.join(CACHE, "cache_esm2.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        n = z["E_mean"].shape[0]
        if n != 1 + N_MUT + N_BACKGROUND:
            raise SystemExit(f"cache has {n} rows, which does not match the current {N_MUT} variants + 400 background mutations: "
                             "delete cache_esm2.npz and cache_lmmd.npz and rerun")
        if "mut_names" in z and [str(s) for s in z["mut_names"]] != NAMES:
            raise SystemExit("the variant list in the cache does not match config.MUTATIONS: "
                             "delete cache_esm2.npz / cache_lmmd.npz and rerun")
        print("[stage 1] loading from cache")
        return z["E_mean"], z["winL2"], z["bg_pos"], z["bg_aa"]
    print("[stage 1] ESM-2 feature extraction")
    for name, pos, ref, mut in MUTATIONS:
        assert WT[pos - 1] == ref, f"{name}: CA07 position {pos} holds {WT[pos-1]}, expected {ref}"
    print("         all reference residues match CA07")
    rng = np.random.default_rng(SEED)
    bg_pos = rng.integers(0, len(WT), N_BACKGROUND)
    bg_aa = np.array([rng.choice([a for a in AA if a != WT[p]]) for p in bg_pos])
    seqs, poss = [WT], [None]
    for name, pos, ref, mut in MUTATIONS:
        seqs.append(WT[:pos - 1] + mut + WT[pos:]); poss.append(pos - 1)
    for p, a in zip(bg_pos, bg_aa):
        seqs.append(WT[:p] + a + WT[p + 1:]); poss.append(int(p))
    print(f"         sequence list: 1 WT + {N_MUT} mutants + {N_BACKGROUND} background = {len(seqs)} sequences")
    from transformers import AutoTokenizer, EsmForMaskedLM
    tok = AutoTokenizer.from_pretrained(ESM2_DIR)
    mlm = EsmForMaskedLM.from_pretrained(ESM2_DIR).to(DEV).eval()
    def hid(batch):
        enc = tok(batch, return_tensors="pt", padding=True,
                  truncation=True, max_length=602).to(DEV)
        with torch.no_grad():
            h = mlm.esm(**enc).last_hidden_state.float().cpu().numpy()
        return h, enc["attention_mask"].cpu().numpy()
    hW, _ = hid([WT])
    hWr = hW[0][1:1 + len(WT)]                      # drop <cls>/<eos>
    E_mean = np.zeros((len(seqs), 1280), dtype=np.float32)
    winL2 = np.zeros((len(seqs), len(WINDOWS)), dtype=np.float32)
    bs = 8
    for k in range(0, len(seqs), bs):
        h, mask = hid(seqs[k:k + bs])
        for j in range(h.shape[0]):
            L = int(mask[j].sum())
            hh = h[j, 1:L - 1]
            E_mean[k + j] = hh.mean(0)              # global mean pooling (used by the LMMD term)
            p0 = poss[k + j]
            if p0 is None:
                continue
            for wi, w in enumerate(WINDOWS):        # local window perturbation (used by S3)
                a, b = max(0, p0 - w), min(len(WT), p0 + w + 1)
                winL2[k + j, wi] = float(np.linalg.norm(hh[a:b].mean(0) - hWr[a:b].mean(0)))
        if k % 80 == 0:
            print(f"         {k}/{len(seqs)}", flush=True)
    np.savez_compressed(cache, E_mean=E_mean, winL2=winL2, bg_pos=bg_pos, bg_aa=bg_aa,
                        mut_names=np.array(NAMES))
    return E_mean, winL2, bg_pos, bg_aa
# Stage 2: human-adaptation direction projections in the LMMD representation space
def stage2_lmmd(df, E_mean):
    cache = os.path.join(CACHE, "cache_lmmd.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        n = z["S1_variants"].shape[1]
        if n != 1 + N_MUT + N_BACKGROUND:
            raise SystemExit(f"cache has {n} columns, which does not match the current {N_MUT} variants + 400 background mutations: "
                             "delete cache_esm2.npz and cache_lmmd.npz and rerun")
        if "mut_names" in z and [str(s) for s in z["mut_names"]] != NAMES:
            raise SystemExit("the variant list in the cache does not match config.MUTATIONS: "
                             "delete cache_esm2.npz / cache_lmmd.npz and rerun")
        print("[stage 2] loading from cache (delete cache_lmmd.npz to recompute)")
        return z["S1_variants"], z["S3_variants"]
    print("[stage 2] estimating the human-adaptation direction in the LMMD representation space")
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    import torch as _t
    s_pt = _t.load(os.path.join(FEAT_DIR, "source_features.pt"), map_location="cpu")
    t_pt = _t.load(os.path.join(FEAT_DIR, "target_features.pt"), map_location="cpu")
    y_src, y_tgt = s_pt["labels"].numpy(), t_pt["labels"].numpy()
    ds = df[df.domain == "source"].reset_index(drop=True)
    dt = df[df.domain == "target"].reset_index(drop=True)
    assert len(ds) == len(y_src) and len(dt) == len(y_tgt), "feature row count does not match the CSV"
    h1_s = (ds["subtype"].values == "H1N1"); h1_t = (dt["subtype"].values == "H1N1")
    print(f"         training sequences: source {len(y_src)} / target {len(y_tgt)}; "
          f"of which H1N1 {h1_s.sum()} / {h1_t.sum()}")
    bin_all = (np.concatenate([y_src, y_tgt]) == HUM).astype(int)
    S1v, S3v = [], []
    for cfg, use_res in LMMD_CONFIGS:
        models = load_models(cfg, use_res)
        def layers(X):
            X = X.to(DEV)
            out = {"attn": [], "bot": []}
            with torch.no_grad():
                for m in models:
                    acc = {"attn": [], "bot": []}
                    for k in range(0, len(X), 4096):
                        a, b = m(X[k:k + 4096])
                        acc["attn"].append(a.cpu()); acc["bot"].append(b.cpu())
                    for key in out:
                        out[key].append(torch.cat(acc[key]))
            return {k: torch.stack(v).mean(0).numpy() for k, v in out.items()}
        Ls = layers(s_pt["features"].float())
        Lt = layers(t_pt["features"].float())
        Q = layers(torch.tensor(E_mean, dtype=torch.float32))
        del models; torch.cuda.empty_cache()
        # bottleneck layer: direction between the class centroids (two sequence scopes)
        As, At, Aq = Ls["bot"], Lt["bot"], Q["bot"]
        for scope, ss, tt in [("all subtypes", np.ones(len(As), bool), np.ones(len(At), bool)),
                              ("H1N1 only", h1_s, h1_t)]:
            X = np.vstack([As[ss], At[tt]]); Y = np.concatenate([y_src[ss], y_tgt[tt]])
            u = unit(X[Y == HUM].mean(0)
                     - (X[Y == SWI].mean(0) + X[Y == AVI].mean(0)) / 2)
            pr = (Aq - Aq[0]) @ u
            bg = pr[N_MUT + 1:]
            S1v.append((pr - bg.mean()) / bg.std())
            print(f"         S1 | {cfg:10s} / {scope:6s} background sd={bg.std():.5f}")
        # attention layer: the LDA human-vs-non-human discriminant direction (two sequence scopes)
        As, At, Aq = Ls["attn"], Lt["attn"], Q["attn"]
        for scope, ss, tt in [("all subtypes", np.ones(len(As), bool), np.ones(len(At), bool)),
                              ("H1N1 only", h1_s, h1_t)]:
            X = np.vstack([As[ss], At[tt]]); Y = np.concatenate([y_src[ss], y_tgt[tt]])
            u = unit(LinearDiscriminantAnalysis(n_components=1)
                     .fit(X, (Y == HUM).astype(int)).coef_[0])
            pr = (Aq - Aq[0]) @ u
            bg = pr[N_MUT + 1:]
            S3v.append((pr - bg.mean()) / bg.std())
            print(f"         S3 | {cfg:10s} / {scope:6s} background sd={bg.std():.5f}")
    S1v, S3v = np.array(S1v), np.array(S3v)
    np.savez_compressed(cache, S1_variants=S1v, S3_variants=S3v,
                        mut_names=np.array(NAMES))
    return S1v, S3v
# Stage 3: assemble S
def stage3_assemble(winL2, S1v, S3v):
    print("[stage 3] assembling S")
    bg = slice(N_MUT + 1, None)
    # The three components: each is first averaged over all variants, then divided by its own
    # background standard deviation, and finally summed with equal weights:  S = S1 + S2 + W_ESM2 * S3
    S1_raw = S1v.mean(0)                     # bottleneck layer: mean over 4 variants
    # the attention layer uses LDA (it estimates a 512x512 within-class covariance and is
    # sensitive to sample size), so only the two directions estimated on "all subtypes" are
    # used (variant indices 0 and 2); the two H1N1-only estimates are poor.
    S2_raw = S3v[[0, 2]].mean(0)             # attention layer: mean over 2 variants
    zs = []
    for wi, w in enumerate(WINDOWS):         # context: the three windows standardised, then averaged
        v = winL2[:, wi]
        mu, sd = v[bg].mean(), v[bg].std()
        zs.append((v - mu) / sd)
        print(f"         ±{w:<2d} window  background mean={mu:.4f} sd={sd:.4f}")
    S3_raw = np.mean(zs, axis=0)

    sd1, sd2, sd3 = S1_raw[bg].std(), S2_raw[bg].std(), S3_raw[bg].std()
    S1, S2, S3 = S1_raw / sd1, S2_raw / sd2, S3_raw / sd3
    print(f"         component background sd: S1 = {sd1:.4f}   S2 = {sd2:.4f}   S3 = {sd3:.4f}")
    print(f"         correlation: corr(S1,S2) = {np.corrcoef(S1_raw[bg], S2_raw[bg])[0,1]:+.4f}"
          f"   corr(S1,S3) = {np.corrcoef(S1_raw[bg], S3_raw[bg])[0,1]:+.4f}"
          f"   corr(S2,S3) = {np.corrcoef(S2_raw[bg], S3_raw[bg])[0,1]:+.4f}")
    print(f"         S = S1 + S2 + {W_ESM2:g}*S3   (W_ESM2 = 1 means equal-weight summation)")
    print(f"         sd_bg(S) = {(S1 + S2 + W_ESM2 * S3)[bg].std():.4f}")

    #  S is reported for all 17 variants; N156K has no delta (Rescued = 0).
    #  Two rank columns: rank among all 17 variants and rank among the 16 rescuable variants.
    rows = []
    for i, (nm, pos, _ref, _mut) in enumerate(MUTATIONS):
        j = i + 1                                   # index 0 is WT
        rows.append({
            "Mutation": nm,
            "Pos_raw": pos,
            "S1_bottleneck": S1[j],
            "S2_attention": S2[j],
            "S3_context": S3[j],
            "LMMD_term": (S1 + S2)[j],              # sum of the two domain-adaptation components
            "ESM2_term": S3[j],                     # context component
            "Rescued": int(nm not in NO_GROWTH),    # whether the mutation was rescued in the experiments
        })
    out = pd.DataFrame(rows)
    out["S"] = out["LMMD_term"] + W_ESM2 * out["ESM2_term"]
    out["Rank_S"] = out["S"].rank(ascending=False)
    out["Rank_S_rescued"] = out["S"].where(out.Rescued == 1).rank(ascending=False)
    out = out.sort_values("S", ascending=False).reset_index(drop=True)
    pd.set_option("display.width", 220)
    print("\n" + "=" * 82)
    print(f"Index S = S1 + S2 + {W_ESM2:g}*S3     (S > 0 is approximately better than a random single substitution)")
    print(f"{len(out)} variants / 16 sites (including N156K, which was not rescued and has no delta)")
    print("=" * 82)
    print(out.to_string(index=False, na_rep="—"))
    print(f"\n  Note: Rank_S is the rank among the {len(out)} variants; "
          f"Rank_S_rescued is the rank among the 16 rescuable variants.")
    out.to_csv(os.path.join(RESULTS, "S_signals.csv"), index=False, encoding="utf-8-sig")
    print(f"[saved] {os.path.join(RESULTS, 'S_signals.csv')}")
    return out
def main():
    if not check_inputs():
        return
    df = pd.read_csv(GISAID_CSV)
    WT = df.loc[df.accession == WT_ACCESSION, "sequence"].values[0].upper()
    print(f"CA07 wild type: {len(WT)} aa")
    print(f"Compute device: {DEV}\n")
    E_mean, winL2, bg_pos, bg_aa = stage1_esm2(df, WT)
    S1v, S3v = stage2_lmmd(df, E_mean)
    stage3_assemble(winL2, S1v, S3v)
    print("\nNext step: run 13_replication_statistics.py to produce the result tables and statistics.")
if __name__ == "__main__":
    main()
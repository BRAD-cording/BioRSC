#!/usr/bin/env python3
"""up4_deg_readout: DEG / perturbation-effect readout axis for the BioRSC weight-ablation study.

CPU only (no torch, no GPU). Reads existing artifacts in /home/ubuntu/bior/work,
creates ONLY new up4_* files, and writes the gate JSON incrementally.
Output: /home/ubuntu/BioRSC/gates/up4_deg_readout.json
"""
import os, json, time, gc, hashlib
import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata

W = "/home/ubuntu/bior/work/"
GATES = "/home/ubuntu/BioRSC/gates/up4_deg_readout.json"
N_BOOT = 500
BOOT_SEED = 0
T0 = time.time()

def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

def save(obj):
    tmp = GATES + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, GATES)

def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()

def l2(Z):
    Z = np.asarray(Z, dtype=np.float64)
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)

def cos_sim_from(M):
    Mn = l2(M)
    return Mn @ Mn.T

def centered_cos_from(M):
    M = np.asarray(M, dtype=np.float64)
    return cos_sim_from(M - M.mean(axis=1, keepdims=True))

def point_spearman(a, b):
    ra = rankdata(a); rb = rankdata(b)
    ra = ra - ra.mean(); rb = rb - rb.mean()
    return float((ra * rb).sum() / (np.sqrt((ra ** 2).sum() * (rb ** 2).sum()) + 1e-12))

def rank_center(A):
    R = rankdata(A, axis=1)
    R -= R.mean(axis=1, keepdims=True)
    return R

def boot_rho_from_rank(RA, B):
    RB = rank_center(B)
    num = (RA * RB).sum(axis=1)
    den = np.sqrt((RA ** 2).sum(axis=1) * (RB ** 2).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = np.where(den > 1e-12, num / den, np.nan)
    return rho

def ci(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return [None, None]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]

out = {
    "status": "INCOMPLETE",
    "stage": "start",
    "started_utc": now(),
    "task": "up4 DEG / perturbation-effect readout (Panel-R3 BR dimension 3 mitigation)",
    "note": "written incrementally; INCOMPLETE until status=COMPLETE",
}
save(out)

# ---------------- load metadata ----------------
d0 = np.load(W + "stepB_scf_embeddings.npz", allow_pickle=True)
C_base = d0["C"].astype(np.float32)
labels = d0["labels"].astype(str)
types = d0["types"].astype(str)
idx = d0["idx"].astype(np.int64)
pert_mask = types == "pert"
ctrl_mask = ~pert_mask
classes = sorted(set(labels[pert_mask]))
P = len(classes)
cls_index = {c: i for i, c in enumerate(classes)}
assert P == 105 and int(pert_mask.sum()) == 3150 and int(ctrl_mask.sum()) == 500, (P, pert_mask.sum(), ctrl_mask.sum())
pl = labels[pert_mask]
assert all(pl[i * 30:(i + 1) * 30].tolist() == [c] * 30 for i, c in enumerate(classes)), "labels not grouped in sorted class order"
out["data"] = {
    "stepB_rows": int(len(idx)),
    "pert_cells": int(pert_mask.sum()),
    "ctrl_cells": int(ctrl_mask.sum()),
    "n_pert_classes": P,
    "cells_per_class": 30,
    "classes_head": classes[:5],
    "classes_sorted_block_order_verified": True,
}
save(out)
print("meta ok", out["data"]["pert_cells"], out["data"]["ctrl_cells"], flush=True)

# ---------------- stage 1: DE signatures ----------------
nm = np.load(W + "norman_norm.npz", allow_pickle=True)
nrow, ncol = [int(v) for v in nm["shape"]]
X = sp.csr_matrix((nm["data"], nm["indices"], nm["indptr"]), shape=(nrow, ncol))
Xsub = X[idx]
del X, nm
gc.collect()
n_genes = int(Xsub.shape[1])
ctrl_mean = np.asarray(Xsub[ctrl_mask].mean(axis=0)).ravel().astype(np.float32)
means = np.zeros((P, n_genes), dtype=np.float32)
for c in classes:
    rows = np.where(labels == c)[0]
    means[cls_index[c]] = np.asarray(Xsub[rows].mean(axis=0)).ravel()
delta = (means - ctrl_mean[None, :]).astype(np.float32)
del Xsub, means
gc.collect()
np.savez_compressed(W + "up4_deg_delta.npz", delta=delta, classes=np.array(classes))

# cross-check against the earlier gate1 delta (if same controls -> near identical)
g1 = np.load(W + "norman_gate1.npz", allow_pickle=True)
gde = g1["delta"].astype(np.float32)
gpert = g1["pert_genes"].astype(str)
gidx = {g: i for i, g in enumerate(gpert)}
common = [c for c in classes if c in gidx]
cal = []
maxabs_rows = []
for c in common:
    a = delta[cls_index[c]]; b = gde[gidx[c]]
    cal.append(float(np.corrcoef(a, b)[0, 1]))
    maxabs_rows.append(float(np.max(np.abs(a - b))))
cal = np.array(cal)
cross = {
    "n_compared": int(len(common)),
    "mean_pearson_row_vs_gate1": float(cal.mean()),
    "min_pearson_row_vs_gate1": float(cal.min()),
    "max_abs_diff": float(np.max(maxabs_rows)),
    "note": "gate1 delta (105x33694) used only as a sanity cross-check; primary DE here recomputed from norman_norm rows at stepB idx with 500 ctrl",
}
out["stage"] = "de_done"
out["de_signature"] = {
    "definition": "delta_p(g) = mean_{30 cells of perturbation p} x - mean_{500 non-targeting controls (types!='pert')} x, from norman_norm.npz rows at stepB idx (3650 = 3150 pert + 500 ctrl); x = log-normalized expression; all 33694 genes; no variance weighting / no FDR filtering",
    "n_genes": n_genes,
    "class_order": "sorted alphabetical, identical to stepB pert label blocks (30 rows each)",
    "mean_delta_l2_norm": float(np.linalg.norm(delta, axis=1).mean()),
    "median_frac_genes_abs_delta_gt_0.1": float(np.median((np.abs(delta) > 0.1).mean(axis=1))),
    "gate1_crosscheck": cross,
    "saved": "up4_deg_delta.npz",
}
save(out)
print("stage1 DE done", json.dumps(cross)[:200], flush=True)

# ---------------- stage 2: DE similarity variants ----------------
iu, ju = np.triu_indices(P, 1)
S_de = {}
S_de["pearson_across_genes"] = centered_cos_from(delta)          # primary
S_de["raw_cosine"] = cos_sim_from(delta)
topk = 200
absd = np.abs(delta)
top_idx = np.argpartition(absd, -topk, axis=1)[:, -topk:]
dk = np.zeros_like(delta)
rr = np.arange(P)[:, None]
dk[rr, top_idx] = delta[rr, top_idx]
S_de["top200_masked_cosine"] = cos_sim_from(dk)
Rd = rankdata(delta, axis=1)
S_de["spearman_across_genes"] = centered_cos_from(Rd)
del dk, absd, Rd
gc.collect()

de_var_summary = {
    k: float(np.abs(v[iu, ju] - S_de["pearson_across_genes"][iu, ju]).mean()) for k, v in S_de.items() if k != "pearson_across_genes"
}

# ---------------- stage 2b: embedding centroid similarities ----------------
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def load_cond(fn):
    if fn.endswith(".npy"):
        return np.load(W + fn).astype(np.float32)
    d = np.load(W + fn, allow_pickle=True)
    return d["C"].astype(np.float32)

def centroids_from(E):
    return np.asarray(E, dtype=np.float64)[pert_mask].reshape(P, 30, -1).mean(axis=1)

def prep_published(E):
    Z = StandardScaler().fit_transform(E.astype(np.float64))
    Z = PCA(n_components=256, random_state=0).fit_transform(Z).astype(np.float32)
    return Z

cond_files = {
    "scf": {"base": None, "rand_head_50": "compress_rand_head_50.npy", "rand_head_70": "compress_rand_head_70.npy",
            "rand_head_90": "compress_rand_head_90.npy", "rand_ffn_90": "compress_rand_ffn_90.npy"},
    "gf": {"base": "gf_base_emb.npy", "rand_head_50": "gf_rand_head_50.npy", "rand_head_70": "gf_rand_head_70.npy",
           "rand_head_90": "gf_rand_head_90.npy", "rand_ffn_90": "gf_rand_ffn_90.npy"},
}

S_emb = {}
for model in ["scf", "gf"]:
    for cond, fn in cond_files[model].items():
        Ecur = C_base if fn is None else load_cond(fn)
        assert Ecur.shape[0] == 3650, (model, cond, Ecur.shape)
        cen = centroids_from(Ecur)
        s_raw = cos_sim_from(cen)
        s_l2c = cos_sim_from(centroids_from(l2(Ecur)))
        Ep = prep_published(Ecur)
        s_prep = cos_sim_from(centroids_from(Ep))
        S_emb[(model, cond)] = {"raw_centroid_cosine": s_raw,
                                "cell_l2_then_centroid": s_l2c,
                                "published_prep_pca256": s_prep}
        del Ecur, Ep, cen
        gc.collect()
print("stage2 sims done", round(time.time() - T0, 1), flush=True)

# ---------------- stage 3: point alignments + neighbor metrics ----------------
def neighbor_metrics(S_de_m, S_em):
    pc = S_de_m.copy(); np.fill_diagonal(pc, -np.inf)
    ec = S_em.copy(); np.fill_diagonal(ec, -np.inf)
    de_top = np.argsort(-pc, axis=1)[:, :5]
    em_top = np.argsort(-ec, axis=1)[:, :5]
    ov = np.empty(P); t1 = np.empty(P); t1m = np.empty(P)
    for i in range(P):
        es = set(int(v) for v in em_top[i])
        ov[i] = len(set(int(v) for v in de_top[i]) & es) / 5.0
        t1[i] = 1.0 if int(de_top[i, 0]) in es else 0.0
        t1m[i] = 1.0 if int(de_top[i, 0]) == int(em_top[i, 0]) else 0.0
    return ov, t1, t1m

def align_point(Sde, Sem):
    return point_spearman(Sde[iu, ju], Sem[iu, ju])

out["stage"] = "sims_point"
out["de_similarity_variants"] = {
    "primary": "pearson_across_genes = cosine on mean-centered DE vectors (Pearson correlation across the 33694 genes)",
    "variants": {k: {"mean_abs_diff_vs_primary_on_upper_tri": de_var_summary.get(k)} for k in S_de},
}
out["per_condition"] = {}
for model in ["scf", "gf"]:
    out["per_condition"][model] = {}
    for cond in cond_files[model]:
        sims = S_emb[(model, cond)]
        al_de = {vn: align_point(Sd, sims["raw_centroid_cosine"]) for vn, Sd in S_de.items()}
        al_em = {vn: align_point(S_de["pearson_across_genes"], sims[vn]) for vn in sims}
        ov, t1, t1m = neighbor_metrics(S_de["pearson_across_genes"], sims["raw_centroid_cosine"])
        out["per_condition"][model][cond] = {
            "model": "scF" if model == "scf" else "GF",
            "de_alignment_spearman": float(al_de["pearson_across_genes"]),
            "de_alignment_by_de_variant": {k: float(v) for k, v in al_de.items()},
            "de_alignment_by_embed_variant": {k: float(v) for k, v in al_em.items()},
            "neighbor_top5": {
                "top5_overlap_mean": float(ov.mean()),
                "top1_in_top5_rate": float(t1.mean()),
                "top1_match_rate": float(t1m.mean()),
            },
        }
    save(out)
print("stage3 point done", round(time.time() - T0, 1), flush=True)

# ---------------- stage 4: bootstrap (500 x, seed 0) ----------------
rng = np.random.RandomState(BOOT_SEED)
S_idx = rng.randint(0, P, size=(N_BOOT, P))
np.savez_compressed(
    W + "up4_deg_similarity.npz",
    **{"de_" + k: v for k, v in S_de.items()},
    **{("emb_%s_%s_raw" % (m, c)): S_emb[(m, c)]["raw_centroid_cosine"]
       for m in ["scf", "gf"] for c in cond_files[m]},
)
de_rank = {}
for vn, S in S_de.items():
    A = S[S_idx[:, iu], S_idx[:, ju]]
    de_rank[vn] = rank_center(A)
    del A
gc.collect()

boot_main = {}
for model in ["scf", "gf"]:
    for cond in cond_files[model]:
        sims = S_emb[(model, cond)]
        rec = out["per_condition"][model][cond]
        Bmain = sims["raw_centroid_cosine"][S_idx[:, iu], S_idx[:, ju]]
        rb_main = boot_rho_from_rank(de_rank["pearson_across_genes"], Bmain)
        rb_top = boot_rho_from_rank(de_rank["top200_masked_cosine"], Bmain)
        boot_main[(model, cond)] = rb_main
        rec["de_alignment_spearman_ci"] = {
            "point": rec["de_alignment_spearman"],
            "boot_mean": float(np.nanmean(rb_main)),
            "ci95": ci(rb_main),
            "sd": float(np.nanstd(rb_main)),
            "n_boot": N_BOOT, "seed": BOOT_SEED,
            "scheme": "class-level bootstrap: draw 105 perturbation classes with replacement; same draws across conditions (paired); Spearman recomputed over resampled upper-triangle pairs",
        }
        rec["de_alignment_top200_ci"] = {
            "point": rec["de_alignment_by_de_variant"]["top200_masked_cosine"],
            "ci95": ci(rb_top),
        }
        ov, t1, t1m = neighbor_metrics(S_de["pearson_across_genes"], sims["raw_centroid_cosine"])
        rec["neighbor_top5_ci"] = {
            "overlap": {"point": float(ov.mean()), "ci95": ci(ov[S_idx].mean(axis=1))},
            "top1_in_top5": {"point": float(t1.mean()), "ci95": ci(t1[S_idx].mean(axis=1))},
            "top1_match": {"point": float(t1m.mean()), "ci95": ci(t1m[S_idx].mean(axis=1))},
        }
        del Bmain, rb_top
        gc.collect()
    save(out)
print("stage4 bootstrap done", round(time.time() - T0, 1), flush=True)

# ---------------- stage 5: deltas + verdict ----------------
def call_from_ci(ci_, point):
    lo, hi = ci_
    if lo is None:
        return "INCONCLUSIVE"
    if hi < 0:
        return "degrades"
    if lo > 0:
        return "improves"
    return "no_clear_change"

deltas = {}
verdict = {"de_alignment_mean": {}, "per_condition_deltas": {}, "notes": {}}
for model in ["scf", "gf"]:
    base_pt = out["per_condition"][model]["base"]["de_alignment_spearman"]
    bb = boot_main[(model, "base")]
    deltas[model] = {}
    verdict["de_alignment_mean"][model] = {"base": float(base_pt)}
    for cond in cond_files[model]:
        if cond == "base":
            continue
        pt = out["per_condition"][model][cond]["de_alignment_spearman"]
        d_b = boot_main[(model, cond)] - bb
        d_ci = ci(d_b)
        d = {
            "point_ablation": float(pt),
            "point_base": float(base_pt),
            "delta_point": float(pt - base_pt),
            "delta_boot_mean": float(np.nanmean(d_b)),
            "delta_ci95": d_ci,
            "p_boot_delta_lt_0": float(np.nanmean(d_b < 0)),
            "call": call_from_ci(d_ci, pt - base_pt),
        }
        deltas[model][cond] = d
        verdict["de_alignment_mean"][model][cond] = float(pt)
        verdict["per_condition_deltas"].setdefault(model, {})[cond] = {
            "delta": d["delta_point"], "ci95": d_ci, "p_lt_0": d["p_boot_delta_lt_0"], "call": d["call"]}
    verdict["de_alignment_mean"][model]["mean_over_conditions"] = float(
        np.mean([verdict["de_alignment_mean"][model][c] for c in cond_files[model]]))
out["deltas"] = deltas

ks = {}
for model in ["scf", "gf"]:
    k = "scf_head90" if model == "scf" else "gf_head90"
    d = deltas[model]["rand_head_90"]
    ks[k] = {
        "base": float(out["per_condition"][model]["base"]["de_alignment_spearman"]),
        "rand_head_90": float(out["per_condition"][model]["rand_head_90"]["de_alignment_spearman"]),
        "delta": d["delta_point"], "delta_ci95": d["delta_ci95"], "p_lt_0": d["p_boot_delta_lt_0"],
        "ablation_degrades": bool(d["call"] == "degrades"),
        "call": d["call"],
    }
out["verdict"] = verdict
out["verdict"]["scf_head90"] = ks["scf_head90"]
out["verdict"]["gf_head90"] = ks["gf_head90"]
out["verdict"]["degrades_rule"] = "degrades iff point delta (ablation - base) < 0 and paired class-bootstrap 95% CI upper bound < 0 (500 draws, seed 0, same resample across conditions). No multiple-comparison correction; exploratory."

out["method"] = {
    "step1_de_signature": "delta_p(g) = mean over the 30 perturbed cells of class p minus mean over the 500 control cells (types!='pert') in norman_norm.npz (log-normalized expression, CSR), rows restricted to stepB idx (3650 = 105x30 pert + 500 ctrl). All 33694 genes. No per-gene variance weighting.",
    "step2_embedding_centroids": "per condition: 105 centroids = mean of 30 perturbed-cell embeddings (rows in the same stepB order); 105x105 cosine similarity matrix of centroids. scF: base = stepB C, ablations = compress_*.npy; GF: base = gf_base_emb.npy, ablations = gf_*.npy.",
    "step3_de_similarity": "105x105 DE-signature similarity; primary = Pearson correlation across the 33694 genes between delta vectors (= cosine on mean-centered DE vectors). Variants: raw cosine; top-200 |delta| masked cosine (per perturbation); Spearman across genes.",
    "step4_alignment": "Spearman rank correlation between the 5460 upper-triangle entries of the DE-similarity matrix and the embedding-centroid similarity matrix (no diagonal). Also neighbour metrics: per p, top-5 DE neighbours vs top-5 embedding-centroid neighbours -> mean overlap fraction (top5_overlap), rate that the DE top-1 neighbour is in the embedding top-5 (top1_in_top5 = hit@1 as specified), exact top-1 match rate.",
    "step5_ci": "bootstrap: 105 perturbation classes resampled with replacement, 500 draws, seed 0; same resamples reused across conditions (paired delta CI). 95% CI = 2.5/97.5 percentiles. Spearman recomputed on the resampled pair entries using average ranks for ties.",
    "step6_sensitivity": "embedding variants (raw centroid cosine [primary]; cell-level L2 then centroid; study published prep = StandardScaler -> PCA-256 (rs=0, fit on all 3650 rows) -> L2 -> centroid cosine) and DE variants cross-tabulated (point estimates).",
    "not_done": "no new model forward passes; no new training; cell-type axis out of scope.",
}

out["sensitivity_summary"] = {
    "de_variant_alignment_scf": {c: out["per_condition"]["scf"][c]["de_alignment_by_de_variant"] for c in cond_files["scf"]},
    "de_variant_alignment_gf": {c: out["per_condition"]["gf"][c]["de_alignment_by_de_variant"] for c in cond_files["gf"]},
    "embed_variant_alignment_scf": {c: out["per_condition"]["scf"][c]["de_alignment_by_embed_variant"] for c in cond_files["scf"]},
    "embed_variant_alignment_gf": {c: out["per_condition"]["gf"][c]["de_alignment_by_embed_variant"] for c in cond_files["gf"]},
}

out["not_assessed"] = [
    "cell-type axis (out of scope by task; perturb axis only)",
    "per-gene statistical significance / FDR of DE (no p-values; mean-difference signatures only)",
    "generalization to held-out perturbations / unseen perturbations (no model training or prediction; descriptive readout of existing embeddings)",
    "external DEG validation (e.g., L1000 / independent Perturb-seq signature concordance)",
    "basis of the embedding differences under ablation (no mechanistic claim about attention/FFN)",
    "robustness across ablation random seeds (embeddings from one seed, rs=123 in compress_sweep)",
    "alternative control handling (e.g., gemgroup-centered, batch-corrected DE)",
]
out["risks"] = [
    "DE definition sensitivity: mean difference on log-normalized data with 30 pert cells vs 500 shared controls; no variance weighting, no FDR; the 500 controls are shared across all 105 signatures so DE-signature similarity has correlated noise; all 33,694 genes included (many unexpressed -> correlations diluted). top200 variant reported as sensitivity; direction of base-vs-ablation effect must be checked across variants.",
    "top-200 masked cosine keeps only each perturbation's own top-200 |delta| genes -> sparse overlap -> similarity mostly reflects shared top genes; treat as sensitivity only, not primary.",
    "embedding centroid cosine anisotropy: raw embeddings have large mean-norm structure; centroid cosine can be dominated by common direction. Sensitivity: cell-L2 and the study's prep (StandardScaler->PCA-256->L2) centroid cosine reported at point level.",
    "CI interpretation: bootstrap resamples 105 perturbations, but the 5460 pair entries are dependent; the class-level bootstrap treats perturbations as independent units and is the natural unit, but pair-level dependence is not modelled -> CI is heuristic, not a formal test. No multiple-comparison correction across conditions (exploratory).",
    "n=105 perturbations from one Perturb-seq dataset (Norman); single cell line (K562) -> external validity limited.",
    "scF ablations use compress_* embeddings computed in a separate sweep (same seed 123), while GF ablations come from geneformer_sweep.py; both assumed aligned to stepB row order (verified shapes 3650 and label block structure only).",
]
out["budget"] = {"wall_sec": round(time.time() - T0, 1), "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
                 "cpu_only": True, "gpu": "not used"}
out["stage"] = "complete"
out["status"] = "COMPLETE"
out["finished_utc"] = now()
out["files"] = {
    "script": {"path": W + "up4_deg_readout.py", "md5": md5(W + "up4_deg_readout.py")},
    "de_delta": {"path": W + "up4_deg_delta.npz", "md5": md5(W + "up4_deg_delta.npz")},
    "gate_json": {"path": GATES},
}
save(out)
print("DONE", round(time.time() - T0, 1), "s; json md5", md5(GATES), flush=True)
print("VERDICT", json.dumps({"scf": ks["scf_head90"], "gf": ks["gf_head90"]}), flush=True)

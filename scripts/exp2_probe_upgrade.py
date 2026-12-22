import numpy as np, pandas as pd, json
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
import scipy.sparse as sp

OUT = "/home/ubuntu/bior/work/"
d0 = np.load(OUT + "stepB_scf_embeddings.npz", allow_pickle=True)
sel = d0["idx"]; labs = d0["labels"].astype(str); typs = d0["types"].astype(str)

# gemgroup per cell (batch control)
ci = pd.read_csv("/home/ubuntu/bior/data/norman/GSE133344_filtered_cell_identities.csv.gz")
bc = pd.read_csv("/home/ubuntu/bior/data/norman/GSE133344_filtered_barcodes.tsv.gz", header=None)[0].values
bc2 = pd.Series(np.arange(len(bc)), index=bc)
ci = ci[ci["cell_barcode"].isin(bc2.index)].copy()
ci["idx"] = bc2.reindex(ci["cell_barcode"]).values
ci = ci.set_index("idx")
gg = ci.loc[sel, "gemgroup"].values if "gemgroup" in ci.columns else np.array(["?"]*len(sel))
print("gemgroup col present:", "gemgroup" in ci.columns, "unique:", len(set(gg)), flush=True)

def prep(X):
    Z = StandardScaler().fit_transform(X)
    Z = PCA(n_components=256, random_state=0).fit_transform(Z).astype(np.float32)
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)

def centroid_acc(Z, lp, cv_seed=0):
    skf = StratifiedKFold(5, shuffle=True, random_state=cv_seed)
    per = np.zeros(len(lp), dtype=bool)
    for tr, te in skf.split(Z, lp):
        cc = sorted(set(lp[tr]))
        M = np.stack([Z[tr][lp[tr] == c].mean(0) for c in cc])
        M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
        pred = np.array(cc)[(Z[te] @ M.T).argmax(1)]
        per[te] = (pred == lp[te])
    return float(per.mean()), per

def logistic_acc(Z, lp, cv_seed=0):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
    skf = StratifiedKFold(5, shuffle=True, random_state=cv_seed)
    per = np.zeros(len(lp), dtype=bool)
    for tr, te in skf.split(Z, lp):
        pipe.fit(Z[tr], lp[tr])
        per[te] = (pipe.predict(Z[te]) == lp[te])
    return float(per.mean()), per

res = {}
pert = typs == "pert"
lp = labs[pert]

# --- Exp 3a: GF batch control on saved embeddings ---
for tag, fn in [("base", "gf_base_emb.npy"), ("rand_head_50", "gf_rand_head_50.npy"), ("rand_head_90", "gf_rand_head_90.npy")]:
    C = np.load(OUT + fn)
    Zp = prep(C)[pert]
    a1, per1 = centroid_acc(Zp, lp)
    # gemgroup-centered
    Cb = C.copy()
    for g in np.unique(gg):
        m = gg == g
        Cb[m] -= Cb[m].mean(0)
    Zb = prep(Cb)[pert]
    a2, _ = centroid_acc(Zb, lp)
    res[f"gf_{tag}"] = {"raw": a1, "gemgroup_centered": a2}
    print(f"gf {tag}: raw {a1:.4f} centered {a2:.4f}", flush=True)

# --- Exp 2: probe upgrade on scF + GF base ---
Cscf = np.load(OUT + "compress_rand_head_50.npy")  # any; use base-like? actually need scf base
# scFoundation base embedding not saved separately; recompute probe on gf_base + stepB scf embeddings
Cscf_b = d0["C"].astype(np.float32)  # stepB scFoundation embeddings (3650x3072)
Zs = prep(Cscf_b)[pert]
a_lr, per_lr = logistic_acc(Zs, lp)
a_ct, per_ct = centroid_acc(Zs, lp)
res["scf_base_probes"] = {"centroid": a_ct, "logistic": a_lr}
print("scf base: centroid", round(a_ct,4), "logistic", round(a_lr,4), flush=True)

# per-class accuracy (centroid, scf)
cls = sorted(set(lp))
cls_acc = {c: float(per_ct[lp == c].mean()) for c in cls}
top20 = sorted(cls_acc, key=cls_acc.get, reverse=True)[:20]
res["scf_perclass_top20"] = {c: round(cls_acc[c], 3) for c in top20}
res["scf_perclass_bottom5"] = {c: round(cls_acc[c], 3) for c in sorted(cls_acc, key=cls_acc.get)[:5]}
m = np.isin(lp, top20)
res["scf_strong20_acc"] = float(per_ct[m].mean())
print("scf strong-20 subset acc:", round(res["scf_strong20_acc"], 4), flush=True)

# GF base logistic
Cgf = np.load(OUT + "gf_base_emb.npy")
Zg = prep(Cgf)[pert]
a_lr2, _ = logistic_acc(Zg, lp)
a_ct2, per_ct2 = centroid_acc(Zg, lp)
res["gf_base_probes"] = {"centroid": a_ct2, "logistic": a_lr2}
cls_acc_g = {c: float(per_ct2[lp == c].mean()) for c in cls}
top20g = sorted(cls_acc_g, key=cls_acc_g.get, reverse=True)[:20]
mg = np.isin(lp, top20g)
res["gf_strong20_acc"] = float(per_ct2[mg].mean())
print("gf base: centroid", round(a_ct2,4), "logistic", round(a_lr2,4), "strong20", round(res["gf_strong20_acc"],4), flush=True)

# --- No-FM baseline: raw expression centroid classification ---
Xn = sp.load_npz(OUT + "norman_norm.npz")
Xr = Xn[sel].astype(np.float32)  # log1p normalized expression, same cells
Zr = Xr.toarray() if Xr.shape[1] < 5000 else None
# use sparse-friendly: PCA on dense of 3650 x 33694 is heavy; do TruncatedSVD instead
from sklearn.decomposition import TruncatedSVD
sv = TruncatedSVD(n_components=256, random_state=0).fit_transform(Xr)
sv = sv / (np.linalg.norm(sv, axis=1, keepdims=True) + 1e-12)
Zrp = sv[typs == "pert"]
a_nf, per_nf = centroid_acc(Zrp, lp)
res["nofm_raw_expression"] = {"centroid_svd256": a_nf}
cls_nf = {c: float(per_nf[lp == c].mean()) for c in cls}
top20n = sorted(cls_nf, key=cls_nf.get, reverse=True)[:20]
mn = np.isin(lp, top20n)
res["nofm_strong20_acc"] = float(per_nf[mn].mean())
print("no-FM raw expression: centroid", round(a_nf,4), "strong20", round(res["nofm_strong20_acc"],4), flush=True)

json.dump(res, open(OUT + "exp2_cpu_result.json", "w"), indent=2)
print("DONE", json.dumps(res, indent=1))

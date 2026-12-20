import numpy as np, pandas as pd, scipy.sparse as sp

W = "/home/ubuntu/bior/work/"
X = sp.load_npz(W + "norman_norm.npz")
print("X", X.shape, flush=True)

d = np.load(W + "norman_gate1.npz", allow_pickle=True)
pert_genes = d["pert_genes"]
gene_symbols = d["gene_symbols"]
gene_ids = d["gene_ids"]
pert_counts = d["pert_counts"]

ci = pd.read_csv("/home/ubuntu/bior/data/norman/GSE133344_filtered_cell_identities.csv.gz")
barcodes = pd.read_csv("/home/ubuntu/bior/data/norman/GSE133344_filtered_barcodes.tsv.gz", header=None)[0].values
bc2idx = pd.Series(np.arange(len(barcodes)), index=barcodes)
ci = ci[ci["cell_barcode"].isin(bc2idx.index)].copy()
ci["idx"] = bc2idx.reindex(ci["cell_barcode"]).values

gi = ci["guide_identity"].astype(str)

def classify(v):
    base = v.split("__")[0]
    toks = [t for t in base.split("_") if t]
    g = [t for t in toks if not t.lower().startswith("negctrl")]
    if len(g) == 0:
        return ("ctrl", "")
    if len(set(g)) == 1:
        return ("single", g[0])
    return ("multi", "+".join(sorted(set(g))))

cls = gi.map(classify)
ci["ptype"] = [c[0] for c in cls]
ci["pgene"] = [c[1] for c in cls]

ctrl_idx = ci.loc[ci["ptype"] == "ctrl", "idx"].values
ctrl_mean = np.asarray(X[ctrl_idx].mean(axis=0)).ravel()
print("ctrl_mean", ctrl_mean.shape, float(ctrl_mean.mean()), float(ctrl_mean.max()))

sing = ci[ci["ptype"] == "single"]
sing = sing[sing["pgene"].isin(pert_genes)]
codes = pd.Categorical(sing["pgene"], categories=list(pert_genes)).codes
G = sp.csr_matrix((np.ones(len(sing), dtype=np.float32), (codes, sing["idx"].values)),
                  shape=(len(pert_genes), X.shape[0]))
sums = G @ X
sums = sums.toarray() if sp.issparse(sums) else np.asarray(sums)
cnt = np.asarray(G.sum(axis=1)).ravel()
print("counts min/max", float(cnt.min()), float(cnt.max()))
means = sums / cnt[:, None]
delta = means - ctrl_mean
print("means max", float(means.max()), "delta sd", float(delta.std()))

np.savez_compressed(W + "norman_gate1.npz",
                    delta=delta.astype(np.float32), means=means.astype(np.float32),
                    ctrl_mean=ctrl_mean.astype(np.float32), pert_genes=pert_genes,
                    pert_counts=cnt.astype(np.int32), gene_symbols=gene_symbols, gene_ids=gene_ids)
print("saved fixed norman_gate1.npz", delta.shape, float(means.max()))

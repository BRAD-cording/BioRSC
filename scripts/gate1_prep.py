import gzip, numpy as np, pandas as pd, scipy.sparse as sp
from itertools import islice

BASE = "/home/ubuntu/bior/data/norman/"
OUT = "/home/ubuntu/bior/work/"

def read_mtx_gz(path):
    with gzip.open(path, "rt") as f:
        line = None
        for line in f:
            if not line.startswith("%"):
                break
        nr, nc, nnz = map(int, line.split())
        rows = np.empty(nnz, dtype=np.int32)
        cols = np.empty(nnz, dtype=np.int32)
        vals = np.empty(nnz, dtype=np.float32)
        off = 0
        CH = 8_000_000
        while off < nnz:
            lines = list(islice(f, CH))
            if not lines:
                break
            arr = np.fromstring("".join(lines), sep=" ", dtype=np.float64).reshape(-1, 3)
            m = arr.shape[0]
            rows[off:off+m] = arr[:,0].astype(np.int32)
            cols[off:off+m] = arr[:,1].astype(np.int32)
            vals[off:off+m] = arr[:,2].astype(np.float32)
            off += m
        print("read nnz", off, "of", nnz, flush=True)
        return nr, nc, rows, cols, vals

nr, nc, rows, cols, vals = read_mtx_gz(BASE + "GSE133344_filtered_matrix.mtx.gz")
print("dims", nr, nc, flush=True)

genes = pd.read_csv(BASE + "GSE133344_filtered_genes.tsv.gz", sep="\t", header=None)
print("genes", genes.shape, genes.iloc[:2].values.tolist())
genes.columns = ["ensg", "symbol"]
barcodes = pd.read_csv(BASE + "GSE133344_filtered_barcodes.tsv.gz", header=None)[0].values
print("barcodes", len(barcodes), barcodes[:2])
ci = pd.read_csv(BASE + "GSE133344_filtered_cell_identities.csv.gz")
print("ci", ci.shape, ci.columns.tolist())

# matrix: genes x cells -> cells x genes
X = sp.csr_matrix((vals, (cols - 1, rows - 1)), shape=(nc, nr), dtype=np.float32)
del rows, cols, vals
print("X shape", X.shape, "nnz", X.nnz, flush=True)

# normalize per cell: log1p(1e4 * count / total)
tot = np.asarray(X.sum(axis=1)).ravel()
tot[tot == 0] = 1
row_idx = np.repeat(np.arange(X.shape[0], dtype=np.int32), np.diff(X.indptr))
X.data = np.log1p(X.data * 1e4 / tot[row_idx])
print("normalized", flush=True)
import os
if not os.path.exists(OUT + "norman_norm.npz"):
    sp.save_npz(OUT + "norman_norm.npz", X)
    print("saved norman_norm.npz", flush=True)

# map barcode -> index
bc2idx = pd.Series(np.arange(len(barcodes)), index=barcodes)
ci = ci[ci["cell_barcode"].isin(bc2idx.index)].copy()
ci["idx"] = bc2idx.reindex(ci["cell_barcode"]).values

# parse guide_identity: "<G1>_<G2>__<G1>_<G2>"
gi = ci["guide_identity"].astype(str)
first = gi.str.split("__").str[0]
parts = first.str.split("_")
def classify(gi_val):
    base = gi_val.split("__")[0]
    toks = [t for t in base.split("_") if t]
    genes_ = [t for t in toks if not t.lower().startswith("negctrl")]
    if len(genes_) == 0:
        return ("ctrl", "")
    if len(set(genes_)) == 1:
        return ("single", genes_[0])
    return ("multi", "+".join(sorted(set(genes_))))
cls = gi.map(classify)
ci["ptype"] = [c[0] for c in cls]
ci["pgene"] = [c[1] for c in cls]
print("ptype counts:\n", ci["ptype"].value_counts().to_string(), flush=True)

g0 = data = None
ctrl_idx = ci.loc[ci["ptype"] == "ctrl", "idx"].values
print("ctrl cells", len(ctrl_idx), flush=True)
ctrl_mean = np.asarray(X[ctrl_idx].mean(axis=0)).ravel()
print("ctrl mean", ctrl_mean.shape, flush=True)

sing = ci[ci["ptype"] == "single"]
counts = sing["pgene"].value_counts()
print("single-gene perturbations:", len(counts), "\n", counts.head(10).to_string(), flush=True)
keep = counts[counts >= 20].index
sing = sing[sing["pgene"].isin(keep)]
genes_p = sorted(sing["pgene"].unique())
print("kept perturbations (>=20 cells):", len(genes_p), flush=True)

G = sp.csr_matrix(
    (np.ones(len(sing), dtype=np.float32),
     (pd.Categorical(sing["pgene"], categories=genes_p).codes, sing["idx"].values)),
    shape=(len(genes_p), X.shape[0]))
means = G @ X  # n_pert x n_genes
means = means.toarray() if sp.issparse(means) else np.asarray(means)
delta = means - ctrl_mean

np.savez_compressed(
    OUT + "norman_gate1.npz",
    delta=delta.astype(np.float32),
    means=means.astype(np.float32),
    ctrl_mean=ctrl_mean.astype(np.float32),
    pert_genes=np.array(genes_p),
    pert_counts=counts.reindex(genes_p).values.astype(np.int32),
    gene_symbols=genes["symbol"].values.astype(str),
    gene_ids=genes["ensg"].values.astype(str),
)
print("saved", OUT + "norman_gate1.npz", delta.shape, flush=True)

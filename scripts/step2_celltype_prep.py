import numpy as np, pandas as pd, scipy.sparse as sp, time, json, sys

OUT = "/home/ubuntu/bior/work/"
DATA = "/home/ubuntu/bior/data/gse131907/"
SFDIR = "/home/ubuntu/BioRSC/backbone/scFoundation/"

gl = pd.read_csv(SFDIR + "OS_scRNA_gene_index.19264.tsv", sep="\t")
sf_genes = gl.iloc[:, 0].astype(str).tolist(); sf_idx = {g: i for i, g in enumerate(sf_genes)}

ann = pd.read_csv(DATA + "GSE131907_Lung_Cancer_cell_annotation.txt.gz", sep="\t")
print("ann", ann.shape, ann["Cell_type.refined"].nunique(), flush=True)
print(ann["Cell_type.refined"].value_counts().to_dict(), flush=True)

# sample 250 cells per refined type, round-robin across samples
rng = np.random.RandomState(7)
sel_rows = []
for t, grp in ann.groupby("Cell_type.refined"):
    by_s = {s: g.sample(frac=1.0, random_state=7).reset_index(drop=True) for s, g in grp.groupby("Sample")}
    picked = []
    si = 0
    while len(picked) < 250:
        s = list(by_s.keys())[si % len(by_s)]
        g = by_s[s]
        if len(g) > 0:
            picked.append(g.iloc[0]); g.drop(g.index[0], inplace=True)
        si += 1
        if si > 100000: break
    sel_rows.extend(picked)
sub = pd.DataFrame(sel_rows)
print("subset", sub.shape, flush=True)
sub.to_csv(OUT + "step2_subset_cells.csv", index=False)

names = set(sub["Index"])
# read matrix header
import gzip
with gzip.open(DATA + "GSE131907_Lung_Cancer_raw_UMI_matrix.txt.gz", "rt") as f:
    header = f.readline().rstrip("\n").split("\t")
col_names = header[1:]
print("matrix cells", len(col_names), flush=True)
pos = {n: i for i, n in enumerate(col_names)}
keep_cols = [pos[n] for n in sub["Index"] if n in pos]
print("kept cols", len(keep_cols), flush=True)
col_order = np.array([pos[n] for n in sub["Index"]])  # aligned with sub rows

t0 = time.time()
gene_rows, col_ids, vals = [], [], []
gcount = 0
for chunk in pd.read_csv(DATA + "GSE131907_Lung_Cancer_raw_UMI_matrix.txt.gz", sep="\t",
                         index_col=0, chunksize=2000):
    genes = chunk.index.astype(str).values
    arr = chunk.iloc[:, keep_cols].values.astype(np.float32)  # genes x kept
    nz = arr > 0
    gi, ci = np.nonzero(nz)
    gene_rows.append(genes[gi]); col_ids.append(ci); vals.append(arr[nz])
    gcount += len(genes)
    if gcount % 10000 < 2000:
        print("genes", gcount, f"{time.time()-t0:.0f}s", flush=True)

gene_rows = np.concatenate(gene_rows); col_ids = np.concatenate(col_ids); vals = np.concatenate(vals)
print("nnz", len(vals), f"{time.time()-t0:.0f}s", flush=True)

# map genes to sf index
sf_col = np.array([sf_idx.get(g, -1) for g in gene_rows])
ok = sf_col >= 0
print("mapped genes", ok.sum(), "/", len(gene_rows), flush=True)
gene_rows, col_ids, vals, sf_col = gene_rows[ok], col_ids[ok], vals[ok], sf_col[ok]

# normalize per cell: log1p(1e4 * c / total)
tot = np.zeros(len(sub))
np.add.at(tot, col_ids, vals)
scale = 1e4 / np.maximum(tot, 1e-9)
vals_n = np.log1p(vals * scale[col_ids]).astype(np.float32)

X = sp.csr_matrix((vals_n, (col_ids, sf_col)), shape=(len(sub), len(sf_genes)))
print("X", X.shape, "nnz", X.nnz, flush=True)
sp.save_npz(OUT + "step2_scf_matrix.npz", X)
sub[["Index", "Sample", "Cell_type.refined", "Cell_subtype", "Sample_Origin"]].to_csv(
    OUT + "step2_subset_labels.csv", index=False)
json.dump({"n_cells": len(sub), "n_genes_sf": len(sf_genes), "nnz": int(X.nnz)},
          open(OUT + "step2_prep_result.json", "w"), indent=2)
print("DONE")

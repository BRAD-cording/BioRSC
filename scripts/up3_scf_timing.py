import sys, time
import numpy as np, pandas as pd, torch, scipy.sparse as sp
sys.path.insert(0, "/home/ubuntu/BioRSC/backbone/scFoundation/model")
from load import load_model_frommmf, gatherData

OUT = "/home/ubuntu/bior/work/"
SFDIR = "/home/ubuntu/BioRSC/backbone/scFoundation/"
dev = torch.device("cuda")
t0 = time.time()
X = sp.load_npz(OUT + "exp4_kras_matrix.npz")
genes = pd.read_csv("/home/ubuntu/bior/data/gse161824/GSE161824_A549_KRAS.rawcounts.genes.csv.gz", header=None)[0].astype(str).tolist()
gl = pd.read_csv(SFDIR + "OS_scRNA_gene_index.19264.tsv", sep="\t")
sf_genes = gl.iloc[:, 0].astype(str).tolist()
sf_idx = {g: i for i, g in enumerate(sf_genes)}
rows, cols = [], []
for i, g in enumerate(genes):
    j = sf_idx.get(g)
    if j is not None:
        rows.append(i); cols.append(j)
P = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (cols, rows)), shape=(len(sf_genes), len(genes)))
X2 = (P @ X.T).T.tocsr()
nnz2 = np.diff(X2.indptr)
print("loaded", round(time.time() - t0, 1), "s; mapped", len(rows), "nnz/cell med", int(np.median(nnz2)), "max", int(nnz2.max()), flush=True)

sfm, sfcfg = load_model_frommmf("/home/ubuntu/bior/scfoundation_hf/models.ckpt", key="cell")
sfm.eval(); pad_id = sfcfg["pad_token_id"]
n_sf = len(sf_genes)
ids_all = torch.arange(19266, device=dev).unsqueeze(0)
print("model loaded", round(time.time() - t0, 1), "s", flush=True)

def sf_embed(idxs):
    out = []
    for i in idxs:
        s, e = X2.indptr[i], X2.indptr[i + 1]
        row = np.zeros(n_sf, dtype=np.float32); row[X2.indices[s:e]] = X2.data[s:e]
        tc = float(row.sum())
        tmp = np.concatenate([row, np.array([4.0, np.log10(max(tc, 1e-6))], dtype=np.float32)])
        px = torch.tensor(tmp, dtype=torch.float32).unsqueeze(0).to(dev)
        lb = px > 0
        x, x_pad = gatherData(px, lb, pad_id)
        pg, _ = gatherData(ids_all.repeat(px.shape[0], 1), lb, pad_id)
        with torch.no_grad():
            h = sfm.token_emb(x.unsqueeze(2).float(), output_weight=0) + sfm.pos_emb(pg)
            ge = sfm.encoder(h, x_pad)
            ce = torch.cat([ge[:, -1, :], ge[:, -2, :], torch.max(ge[:, :-2, :], dim=1).values, ge[:, :-2, :].mean(dim=1)], dim=1)
        out.append(ce.float().cpu())
    return torch.cat(out).numpy()

t0 = time.time()
e = sf_embed(list(range(4)))
print("4 cells", round(time.time() - t0, 1), "s", e.shape, flush=True)
t1 = time.time()
e2 = sf_embed(list(range(4, 12)))
dt = time.time() - t1
print("8 cells", round(dt, 1), "s -> per-cell", round(dt / 8, 3), "s -> est 2970:", round(dt / 8 * 2970), "s", flush=True)
np.save(OUT + "up3_scf_timing_probe.npy", e)
print("DONE", flush=True)

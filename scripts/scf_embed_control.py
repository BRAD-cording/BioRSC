import sys, time, numpy as np, pandas as pd, torch, scipy.sparse as sp
sys.path.insert(0, "/home/ubuntu/BioRSC/backbone/scFoundation/model")
from load import load_model_frommmf, gatherData

OUT = "/home/ubuntu/bior/work/"
SFDIR = "/home/ubuntu/BioRSC/backbone/scFoundation/"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model, cfg = load_model_frommmf("/home/ubuntu/bior/scfoundation_hf/models.ckpt", key="cell")
model.eval()
pad_id = cfg["pad_token_id"]

gl = pd.read_csv(SFDIR + "OS_scRNA_gene_index.19264.tsv", sep="\t")
sf_genes = gl.iloc[:, 0].astype(str).tolist()
sf_idx = {g: i for i, g in enumerate(sf_genes)}

d = np.load(OUT + "norman_gate1.npz", allow_pickle=True)
our_syms = d["gene_symbols"].astype(str)
n_sf = len(sf_genes)

# build selection matrix our 33694 -> sf 19264
rows, cols = [], []
for i, g in enumerate(our_syms):
    j = sf_idx.get(g)
    if j is not None:
        rows.append(i); cols.append(j)
P = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (cols, rows)), shape=(n_sf, len(our_syms)))
print("mapped", len(rows), flush=True)

X = sp.load_npz(OUT + "norman_norm.npz")  # 111668 x 33694 log1p(1e4)
X2 = (P @ X.T).T.tocsr()  # 111668 x 19264
print("X2", X2.shape, "nnz", X2.nnz, flush=True)

# control cells
ci = pd.read_csv("/home/ubuntu/bior/data/norman/GSE133344_filtered_cell_identities.csv.gz")
bc = pd.read_csv("/home/ubuntu/bior/data/norman/GSE133344_filtered_barcodes.tsv.gz", header=None)[0].values
bc2 = pd.Series(np.arange(len(bc)), index=bc)
ci = ci[ci["cell_barcode"].isin(bc2.index)].copy()
ci["idx"] = bc2.reindex(ci["cell_barcode"]).values

def ctype(v):
    base = str(v).split("__")[0]
    toks = [t for t in base.split("_") if t]
    g = [t for t in toks if not t.lower().startswith("negctrl")]
    if len(g) == 0: return "ctrl"
    if len(set(g)) == 1: return "single"
    return "multi"

pt = ci["guide_identity"].map(ctype)
ctrl = ci.loc[pt == "ctrl", "idx"].values
rng = np.random.RandomState(0)
samp = rng.choice(ctrl, size=64, replace=False)

ids_all = torch.arange(19266, device=dev).unsqueeze(0)

def embed_rows(idxs):
    out = []
    t0 = time.time()
    for k, i in enumerate(idxs):
        s, e = X2.indptr[i], X2.indptr[i + 1]
        cols_i = X2.indices[s:e]; vals = X2.data[s:e]
        row = np.zeros(n_sf, dtype=np.float32)
        row[cols_i] = vals
        totalcount = float(row.sum())
        tmp = np.concatenate([row, np.array([4.0, np.log10(max(totalcount, 1e-6))], dtype=np.float32)])
        px = torch.tensor(tmp, dtype=torch.float32).unsqueeze(0).to(dev)
        lab = px > 0
        x, x_pad = gatherData(px, lab, pad_id)
        pg, _ = gatherData(ids_all.repeat(px.shape[0], 1), lab, pad_id)
        with torch.no_grad():
            h = model.token_emb(x.unsqueeze(2).float(), output_weight=0) + model.pos_emb(pg)
            ge = model.encoder(h, x_pad)
            e1 = ge[:, -1, :]; e2 = ge[:, -2, :]
            e3 = torch.max(ge[:, :-2, :], dim=1).values
            e4 = ge[:, :-2, :].mean(dim=1)
            ce = torch.cat([e1, e2, e3, e4], dim=1)
        out.append(ce.float().cpu())
        if k == 0 or k == len(idxs) - 1:
            print("cell", k, "len", int(x.shape[1]), f"{time.time()-t0:.1f}s", flush=True)
    return torch.cat(out)

C = embed_rows(samp)
print("C", C.shape, flush=True)
torch.save({"C": C, "idx": torch.from_numpy(samp)}, OUT + "scf_control_cell_emb.pt")
print("saved")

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
n_sf = len(sf_genes)

d = np.load(OUT + "norman_gate1.npz", allow_pickle=True)
our_syms = d["gene_symbols"].astype(str)
rows, cols = [], []
for i, g in enumerate(our_syms):
    j = sf_idx.get(g)
    if j is not None:
        rows.append(i); cols.append(j)
P = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (cols, rows)), shape=(n_sf, len(our_syms)))
X = sp.load_npz(OUT + "norman_norm.npz")
X2 = (P @ X.T).T.tocsr()
print("X2", X2.shape, flush=True)

ci = pd.read_csv("/home/ubuntu/bior/data/norman/GSE133344_filtered_cell_identities.csv.gz")
bc = pd.read_csv("/home/ubuntu/bior/data/norman/GSE133344_filtered_barcodes.tsv.gz", header=None)[0].values
bc2 = pd.Series(np.arange(len(bc)), index=bc)
ci = ci[ci["cell_barcode"].isin(bc2.index)].copy()
ci["idx"] = bc2.reindex(ci["cell_barcode"]).values

def parse(v):
    base = str(v).split("__")[0]
    toks = [t for t in base.split("_") if t]
    g = [t for t in toks if not t.lower().startswith("negctrl")]
    if len(g) == 0: return ("ctrl", "")
    if len(set(g)) == 1: return ("single", g[0])
    return ("multi", "+".join(sorted(set(g))))

ci[["ptype", "pgene"]] = pd.DataFrame(ci["guide_identity"].map(parse).tolist(), index=ci.index)

rng = np.random.RandomState(0)
sing = ci[ci["ptype"] == "single"]
vc = sing["pgene"].value_counts()
keep = sorted(vc[vc >= 20].index.tolist())
print("classes", len(keep), flush=True)

sel_idx, sel_lab, sel_type = [], [], []
for g in keep:
    ids = sing.loc[sing["pgene"] == g, "idx"].values
    pick = rng.choice(ids, size=min(30, len(ids)), replace=False)
    sel_idx.extend(pick.tolist()); sel_lab.extend([g] * len(pick)); sel_type.extend(["pert"] * len(pick))

ctrl_ids = ci.loc[ci["ptype"] == "ctrl", "idx"].values
cpick = rng.choice(ctrl_ids, size=min(500, len(ctrl_ids)), replace=False)
sel_idx.extend(cpick.tolist()); sel_lab.extend(["ctrl"] * len(cpick)); sel_type.extend(["ctrl"] * len(cpick))

sel_idx = np.array(sel_idx); print("total cells to embed", len(sel_idx), flush=True)

ids_all = torch.arange(19266, device=dev).unsqueeze(0)

def embed_rows(idxs):
    out = []
    t0 = time.time()
    for k, i in enumerate(idxs):
        s, e = X2.indptr[i], X2.indptr[i + 1]
        row = np.zeros(n_sf, dtype=np.float32)
        row[X2.indices[s:e]] = X2.data[s:e]
        totalcount = float(row.sum())
        tmp = np.concatenate([row, np.array([4.0, np.log10(max(totalcount, 1e-6))], dtype=np.float32)])
        px = torch.tensor(tmp, dtype=torch.float32).unsqueeze(0).to(dev)
        lab = px > 0
        x, x_pad = gatherData(px, lab, pad_id)
        pg, _ = gatherData(ids_all.repeat(px.shape[0], 1), lab, pad_id)
        with torch.no_grad():
            h = model.token_emb(x.unsqueeze(2).float(), output_weight=0) + model.pos_emb(pg)
            ge = model.encoder(h, x_pad)
            ce = torch.cat([ge[:, -1, :], ge[:, -2, :],
                            torch.max(ge[:, :-2, :], dim=1).values,
                            ge[:, :-2, :].mean(dim=1)], dim=1)
        out.append(ce.float().cpu())
        if k % 100 == 0:
            print(k, f"{time.time()-t0:.0f}s", flush=True)
    return torch.cat(out)

C = embed_rows(sel_idx)
print("C", C.shape, flush=True)
np.savez_compressed(OUT + "stepB_scf_embeddings.npz", C=C.numpy(),
                    labels=np.array(sel_lab), types=np.array(sel_type), idx=sel_idx)
print("saved stepB_scf_embeddings.npz")

import sys, time, json
import numpy as np, pandas as pd, torch, scipy.sparse as sp
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, "/home/ubuntu/BioRSC/backbone/scFoundation/model")
from load import load_model_frommmf, gatherData

OUT = "/home/ubuntu/bior/work/"
SFDIR = "/home/ubuntu/BioRSC/backbone/scFoundation/"
dev = torch.device("cuda")
SEEDS = [101, 202, 303, 404, 505, 606, 707]

d0 = np.load(OUT + "stepB_scf_embeddings.npz", allow_pickle=True)
sel = d0["idx"]; labs = d0["labels"].astype(str); typs = d0["types"].astype(str)
Xn = sp.load_npz(OUT + "norman_norm.npz")
d = np.load(OUT + "norman_gate1.npz", allow_pickle=True)
gene_syms = d["gene_symbols"].astype(str)

def score_pert(Cemb, cv_seed):
    Z = StandardScaler().fit_transform(Cemb)
    Z = PCA(n_components=256, random_state=0).fit_transform(Z).astype(np.float32)
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    Zp, lp = Z[typs == "pert"], labs[typs == "pert"]
    skf = StratifiedKFold(5, shuffle=True, random_state=cv_seed)
    per = np.zeros(len(lp), dtype=bool)
    for tr, te in skf.split(Zp, lp):
        cc = sorted(set(lp[tr]))
        M = np.stack([Zp[tr][lp[tr] == c].mean(0) for c in cc])
        M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
        pred = np.array(cc)[(Zp[te] @ M.T).argmax(1)]
        per[te] = (pred == lp[te])
    return float(per.mean())

gl = pd.read_csv(SFDIR + "OS_scRNA_gene_index.19264.tsv", sep="\t")
sf_genes = gl.iloc[:, 0].astype(str).tolist(); sf_idx = {g: i for i, g in enumerate(sf_genes)}; n_sf = len(sf_genes)
rows, cols = [], []
for i, g in enumerate(gene_syms):
    j = sf_idx.get(g)
    if j is not None: rows.append(i); cols.append(j)
P = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (cols, rows)), shape=(n_sf, len(gene_syms)))
X2 = (P @ Xn.T).T.tocsr()

sfm, sfcfg = load_model_frommmf("/home/ubuntu/bior/scfoundation_hf/models.ckpt", key="cell")
sfm.eval(); pad_id = sfcfg["pad_token_id"]
slayers = sfm.encoder.transformer_encoder
ids_all = torch.arange(19266, device=dev).unsqueeze(0)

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

sfs = []
for li, L in enumerate(slayers):
    W1 = L.linear1.weight.data; W2 = L.linear2.weight.data
    for c in range(W1.shape[0]):
        sc = (W1[c].pow(2).sum() + W2[:, c].pow(2).sum()).item()
        sfs.append((sc, li, c))
sfs.sort(); sfn = len(sfs)

def szero_f(items):
    with torch.no_grad():
        for _, li, c in items:
            L = slayers[li]
            L.linear1.weight.data[c] = 0; L.linear1.bias.data[c] = 0; L.linear2.weight.data[:, c] = 0
sref = {k: v.detach().clone() for k, v in sfm.state_dict().items()}
def srestore(): sfm.load_state_dict(sref)

res = {}
for s in SEEDS:
    srestore()
    szero_f([sfs[i] for i in range(int(sfn*0.70))])
    key = f"mag_ffn_70_s{s}"
    res[key] = score_pert(sf_embed(sel), s)
    print(f"scf {key}", res[key], flush=True)
srestore()
json.dump(res, open(OUT + "exp1c_magffn_result.json", "w"), indent=2)
print("DONE", flush=True)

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

d0 = np.load(OUT + "stepB_scf_embeddings.npz", allow_pickle=True)
sel = d0["idx"]; labs = d0["labels"].astype(str); typs = d0["types"].astype(str)
print("subset", len(sel), flush=True)

gl = pd.read_csv(SFDIR + "OS_scRNA_gene_index.19264.tsv", sep="\t")
sf_genes = gl.iloc[:, 0].astype(str).tolist(); sf_idx = {g: i for i, g in enumerate(sf_genes)}; n_sf = len(sf_genes)
d = np.load(OUT + "norman_gate1.npz", allow_pickle=True)
our_syms = d["gene_symbols"].astype(str)
rows, cols = [], []
for i, g in enumerate(our_syms):
    j = sf_idx.get(g)
    if j is not None: rows.append(i); cols.append(j)
P = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (cols, rows)), shape=(n_sf, len(our_syms)))
X = sp.load_npz(OUT + "norman_norm.npz")
X2 = (P @ X.T).T.tocsr()
print("X2 ready", flush=True)

model, cfg = load_model_frommmf("/home/ubuntu/bior/scfoundation_hf/models.ckpt", key="cell")
model.eval(); pad_id = cfg["pad_token_id"]
layers = model.encoder.transformer_encoder
ids_all = torch.arange(19266, device=dev).unsqueeze(0)

def embed(idxs):
    out = []
    for i in idxs:
        s, e = X2.indptr[i], X2.indptr[i + 1]
        row = np.zeros(n_sf, dtype=np.float32); row[X2.indices[s:e]] = X2.data[s:e]
        tc = float(row.sum())
        tmp = np.concatenate([row, np.array([4.0, np.log10(max(tc, 1e-6))], dtype=np.float32)])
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
    return torch.cat(out).numpy()

def score(Cemb, seed=0):
    Z = StandardScaler().fit_transform(Cemb)
    Z = PCA(n_components=256, random_state=0).fit_transform(Z).astype(np.float32)
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    Zp, lp = Z[typs == "pert"], labs[typs == "pert"]
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    per = np.zeros(len(lp), dtype=bool)
    for tr, te in skf.split(Zp, lp):
        cc = sorted(set(lp[tr]))
        M = np.stack([Zp[tr][lp[tr] == c].mean(0) for c in cc])
        M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
        pred = np.array(cc)[(Zp[te] @ M.T).argmax(1)]
        per[te] = (pred == lp[te])
    acc = float(per.mean())
    rng = np.random.RandomState(0)
    bs = []
    cls = np.unique(lp)
    for _ in range(500):
        c = rng.choice(cls, size=len(cls), replace=True)
        m = np.isin(lp, c)
        bs.append(float(per[m].mean()))
    return acc, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

# importance scores (sorted)
head_scores = []; ffn_scores = []
for li, L in enumerate(layers):
    Wqkv = L.self_attn.in_proj_weight.data; Wo = L.self_attn.out_proj.weight.data
    for h in range(12):
        a, b = h*64, (h+1)*64
        sc = (Wqkv[a:b].pow(2).sum() + Wqkv[768+a:768+b].pow(2).sum() + Wqkv[1536+a:1536+b].pow(2).sum() + Wo[:, a:b].pow(2).sum()).item()
        head_scores.append((sc, li, h))
    W1 = L.linear1.weight.data; W2 = L.linear2.weight.data
    for c in range(W1.shape[0]):
        sc = (W1[c].pow(2).sum() + W2[:, c].pow(2).sum()).item()
        ffn_scores.append((sc, li, c))
head_scores.sort(); ffn_scores.sort()
nh, nch = len(head_scores), len(ffn_scores)
print("heads", nh, "ffn chans", nch, flush=True)

def zero_heads(items):
    for _, li, h in items:
        L = layers[li]; W = L.self_attn.in_proj_weight.data
        a, b = h*64, (h+1)*64
        W[a:b] = 0; W[768+a:768+b] = 0; W[1536+a:1536+b] = 0
        bb_ = L.self_attn.in_proj_bias.data
        bb_[a:b] = 0; bb_[768+a:768+b] = 0; bb_[1536+a:1536+b] = 0
        L.self_attn.out_proj.weight.data[:, a:b] = 0

def zero_ffn(items):
    for _, li, c in items:
        L = layers[li]
        L.linear1.weight.data[c] = 0; L.linear1.bias.data[c] = 0; L.linear2.weight.data[:, c] = 0

ref = {k: v.detach().clone() for k, v in model.state_dict().items()}
def restore(): model.load_state_dict(ref)

res = {}
acc, lo, hi = score(embed(sel)); res["base"] = [acc, lo, hi]
print("base", res["base"], flush=True)

rs = np.random.RandomState(123)
sweep = [("rand_head_50", "head", "rand", 0.50),
         ("rand_head_70", "head", "rand", 0.70),
         ("rand_head_90", "head", "rand", 0.90),
         ("rand_ffn_50", "ffn", "rand", 0.50),
         ("rand_ffn_70", "ffn", "rand", 0.70),
         ("rand_ffn_90", "ffn", "rand", 0.90),
         ("mag_head_50", "head", "mag", 0.50),
         ("mag_head_70", "head", "mag", 0.70),
         ("mag_ffn_50", "ffn", "mag", 0.50),
         ("mag_ffn_70", "ffn", "mag", 0.70)]

for name, tgt, mode, pct in sweep:
    restore()
    if tgt == "head":
        k = int(nh * pct)
        items = [head_scores[i] for i in (rs.choice(nh, k, replace=False) if mode == "rand" else range(k))]
        zero_heads(items)
    else:
        k = int(nch * pct)
        items = [ffn_scores[i] for i in (rs.choice(nch, k, replace=False) if mode == "rand" else range(k))]
        zero_ffn(items)
    t0 = time.time()
    C = embed(sel)
    res[name] = list(score(C))
    print(name, res[name], f"{time.time()-t0:.0f}s", flush=True)
    np.save(OUT + f"compress_{name}.npy", C)

restore()
json.dump(res, open(OUT + "compress_sweep_result.json", "w"), indent=2)
print("DONE", json.dumps(res, indent=1))

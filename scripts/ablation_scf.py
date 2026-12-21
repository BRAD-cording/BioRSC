import sys, time, json
import numpy as np, pandas as pd, torch, scipy.sparse as sp
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, "/home/ubuntu/BioRSC/backbone/scFoundation/model")
from load import load_model_frommmf, gatherData

OUT = "/home/ubuntu/bior/work/"
SFDIR = "/home/ubuntu/BioRSC/backbone/scFoundation/"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

gl = pd.read_csv(SFDIR + "OS_scRNA_gene_index.19264.tsv", sep="\t")
sf_genes = gl.iloc[:, 0].astype(str).tolist()
sf_idx = {g: i for i, g in enumerate(sf_genes)}
n_sf = len(sf_genes)

d = np.load(OUT + "norman_gate1.npz", allow_pickle=True)
our_syms = d["gene_symbols"].astype(str)
rows, cols = [], []
for i, g in enumerate(our_syms):
    j = sf_idx.get(g)
    if j is not None: rows.append(i); cols.append(j)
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

rng = np.random.RandomState(7)
sing = ci[ci["ptype"] == "single"]
vc = sing["pgene"].value_counts()
cls = sorted(vc[vc >= 20].index.tolist())
sel, labs, typs = [], [], []
for g in cls:
    ids = sing.loc[sing["pgene"] == g, "idx"].values
    pick = rng.choice(ids, size=min(10, len(ids)), replace=False)
    sel += pick.tolist(); labs += [g]*len(pick); typs += ["pert"]*len(pick)
ctrl = ci.loc[ci["ptype"] == "ctrl", "idx"].values
cp = rng.choice(ctrl, size=min(200, len(ctrl)), replace=False)
sel += cp.tolist(); labs += ["ctrl"]*len(cp); typs += ["ctrl"]*len(cp)
sel = np.array(sel); labs = np.array(labs); typs = np.array(typs)
print("subset", len(sel), "classes", len(cls), flush=True)

model, cfg = load_model_frommmf("/home/ubuntu/bior/scfoundation_hf/models.ckpt", key="cell")
model.eval()
pad_id = cfg["pad_token_id"]
layers = model.encoder.transformer_encoder
print("layers", len(layers), type(layers[0]).__name__, flush=True)
l0 = layers[0]
print("attrs:", [n for n, _ in l0.named_children()], flush=True)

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

def score(Cemb):
    Z = StandardScaler().fit_transform(Cemb)
    Z = PCA(n_components=256, random_state=0).fit_transform(Z).astype(np.float32)
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    Zp, lp = Z[typs == "pert"], labs[typs == "pert"]
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    accs = []
    for tr, te in skf.split(Zp, lp):
        cs = {c: Zp[tr][lp[tr] == c].mean(0) for c in np.unique(lp[tr])}
        cc = sorted(cs)
        M = np.stack([cs[c] / (np.linalg.norm(cs[c]) + 1e-12) for c in cc])
        pred = np.array(cc)[(Zp[te] @ M.T).argmax(1)]
        accs.append((pred == lp[te]).mean())
    return float(np.mean(accs))

ref_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

def restore():
    model.load_state_dict(ref_state)

# ---- head / ffn importance bookkeeping
nh = 0; nch = 0
head_scores = []; ffn_scores = []
for li, L in enumerate(layers):
    Wqkv = L.self_attn.in_proj_weight.data  # (2304,768)
    Wo = L.self_attn.out_proj.weight.data   # (768,768)
    for h in range(12):
        a, b = h*64, (h+1)*64
        sc = (Wqkv[a:b].pow(2).sum() + Wqkv[768+a:768+b].pow(2).sum() + Wqkv[1536+a:1536+b].pow(2).sum() + Wo[:, a:b].pow(2).sum()).item()
        head_scores.append((sc, li, h)); nh += 1
    W1 = L.linear1.weight.data; W2 = L.linear2.weight.data
    for c in range(W1.shape[0]):
        sc = (W1[c].pow(2).sum() + W2[:, c].pow(2).sum()).item()
        ffn_scores.append((sc, li, c)); nch += 1
head_scores.sort(); ffn_scores.sort()
print("heads", nh, "ffn chans", nch, flush=True)

def zero_heads(items):
    for _, li, h in items:
        L = layers[li]; W = L.self_attn.in_proj_weight.data
        a, b = h*64, (h+1)*64
        W[a:b] = 0; W[768+a:768+b] = 0; W[1536+a:1536+b] = 0
        bb = L.self_attn.in_proj_bias.data
        bb[a:b] = 0; bb[768+a:768+b] = 0; bb[1536+a:1536+b] = 0
        L.self_attn.out_proj.weight.data[:, a:b] = 0

def zero_ffn(items):
    for _, li, c in items:
        L = layers[li]
        L.linear1.weight.data[c] = 0
        L.linear1.bias.data[c] = 0
        L.linear2.weight.data[:, c] = 0

res = {}
t0 = time.time()
C = embed(sel)
res["base"] = score(C)
print("base", res["base"], f"{time.time()-t0:.0f}s", flush=True)
np.savez_compressed(OUT + "ablation_base_emb.npz", C=C, labels=labs, types=typs)

rs = np.random.RandomState(123)
for pct in [0.10, 0.20, 0.30]:
    restore()
    k = int(nh * pct); idx = rs.choice(nh, k, replace=False)
    zero_heads([head_scores[i] for i in idx])
    res[f"rand_head_{int(pct*100)}"] = score(embed(sel))
    print(f"rand_head_{int(pct*100)}", res[f"rand_head_{int(pct*100)}"], flush=True)

for pct in [0.10, 0.20, 0.30]:
    restore()
    k = int(nch * pct); idx = rs.choice(nch, k, replace=False)
    zero_ffn([ffn_scores[i] for i in idx])
    res[f"rand_ffn_{int(pct*100)}"] = score(embed(sel))
    print(f"rand_ffn_{int(pct*100)}", res[f"rand_ffn_{int(pct*100)}"], flush=True)

for pct in [0.20]:
    restore()
    zero_heads(head_scores[:int(nh*pct)])
    res[f"mag_head_{int(pct*100)}"] = score(embed(sel))
    print(f"mag_head_{int(pct*100)}", res[f"mag_head_{int(pct*100)}"], flush=True)
    restore()
    zero_ffn(ffn_scores[:int(nch*pct)])
    res[f"mag_ffn_{int(pct*100)}"] = score(embed(sel))
    print(f"mag_ffn_{int(pct*100)}", res[f"mag_ffn_{int(pct*100)}"], flush=True)

restore()
json.dump(res, open(OUT + "ablation_result.json", "w"), indent=2)
print("DONE", json.dumps(res, indent=2))

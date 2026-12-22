import sys, time, json
import numpy as np, pandas as pd, torch, scipy.sparse as sp
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, "/home/ubuntu/BioRSC/backbone/scFoundation/model")
from load import load_model_frommmf, gatherData

OUT = "/home/ubuntu/bior/work/"
SFDIR = "/home/ubuntu/BioRSC/backbone/scFoundation/"
dev = torch.device("cuda")

X = sp.load_npz(OUT + "step2_scf_matrix.npz")  # 1750 x 19264 log1p(1e4)
lab_df = pd.read_csv(OUT + "step2_subset_labels.csv")
labs = lab_df["Cell_type.refined"].astype(str).values
samples = lab_df["Sample"].astype(str).values
print("X", X.shape, "types", np.unique(labs, return_counts=True), flush=True)

model, cfg = load_model_frommmf("/home/ubuntu/bior/scfoundation_hf/models.ckpt", key="cell")
model.eval(); pad_id = cfg["pad_token_id"]
layers = model.encoder.transformer_encoder
ids_all = torch.arange(19266, device=dev).unsqueeze(0)
n_sf = X.shape[1]

def embed_rows(M):
    out = []
    for i in range(M.shape[0]):
        s, e = M.indptr[i], M.indptr[i + 1]
        row = np.zeros(n_sf, dtype=np.float32); row[M.indices[s:e]] = M.data[s:e]
        tc = float(row.sum())
        tmp = np.concatenate([row, np.array([4.0, np.log10(max(tc, 1e-6))], dtype=np.float32)])
        px = torch.tensor(tmp, dtype=torch.float32).unsqueeze(0).to(dev)
        lb = px > 0
        x, x_pad = gatherData(px, lb, pad_id)
        pg, _ = gatherData(ids_all.repeat(px.shape[0], 1), lb, pad_id)
        with torch.no_grad():
            h = model.token_emb(x.unsqueeze(2).float(), output_weight=0) + model.pos_emb(pg)
            ge = model.encoder(h, x_pad)
            ce = torch.cat([ge[:, -1, :], ge[:, -2, :],
                            torch.max(ge[:, :-2, :], dim=1).values,
                            ge[:, :-2, :].mean(dim=1)], dim=1)
        out.append(ce.float().cpu())
    return torch.cat(out).numpy()

def score(Cemb, cv_seed=0):
    Z = StandardScaler().fit_transform(Cemb)
    Z = PCA(n_components=256, random_state=0).fit_transform(Z).astype(np.float32)
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    sgkf = StratifiedGroupKFold(5, shuffle=True, random_state=cv_seed)
    per = np.zeros(len(Z), dtype=bool)
    for tr, te in sgkf.split(Z, labs, groups=samples):
        cc = sorted(set(labs[tr]))
        M = np.stack([Z[tr][labs[tr] == c].mean(0) for c in cc])
        M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
        pred = np.array(cc)[(Z[te] @ M.T).argmax(1)]
        per[te] = (pred == labs[te])
    acc = float(per.mean())
    rng = np.random.RandomState(cv_seed)
    cls = np.unique(labs)
    bs = []
    for _ in range(500):
        c = rng.choice(cls, size=len(cls), replace=True)
        m = np.isin(labs, c)
        bs.append(float(per[m].mean()))
    return acc, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

# importance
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

CONDS = [("rand_head_50", "head", "rand", 0.50), ("rand_head_70", "head", "rand", 0.70),
         ("rand_head_90", "head", "rand", 0.90), ("rand_ffn_50", "ffn", "rand", 0.50),
         ("rand_ffn_70", "ffn", "rand", 0.70), ("rand_ffn_90", "ffn", "rand", 0.90),
         ("mag_head_50", "head", "mag", 0.50), ("mag_head_70", "head", "mag", 0.70),
         ("mag_ffn_50", "ffn", "mag", 0.50), ("mag_ffn_70", "ffn", "mag", 0.70)]

res = {}
rs = np.random.RandomState(123)
t0 = time.time()
C = embed_rows(X)
res["base"] = list(score(C))
print("base", res["base"], f"{time.time()-t0:.0f}s", flush=True)
np.save(OUT + "step2_base_emb.npy", C)

for name, tgt, mode, pct in CONDS:
    restore()
    if tgt == "head":
        k = int(nh * pct)
        items = [head_scores[i] for i in (rs.choice(nh, k, replace=False) if mode == "rand" else range(k))]
        zero_heads(items)
    else:
        k = int(nch * pct)
        items = [ffn_scores[i] for i in (rs.choice(nch, k, replace=False) if mode == "rand" else range(k))]
        zero_ffn(items)
    C = embed_rows(X)
    res[name] = list(score(C))
    print(name, res[name], flush=True)
    np.save(OUT + f"step2_{name}.npy", C)

restore()
json.dump(res, open(OUT + "step2_celltype_result.json", "w"), indent=2)
print("DONE", json.dumps(res, indent=1))

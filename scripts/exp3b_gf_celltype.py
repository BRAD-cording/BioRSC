import pickle, time, json
import numpy as np, pandas as pd, torch, scipy.sparse as sp
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from transformers import BertForMaskedLM

OUT = "/home/ubuntu/bior/work/"
GFD = "/home/ubuntu/bior/geneformer_hf/"
dev = torch.device("cuda")

X = sp.load_npz(OUT + "step2_scf_matrix.npz")  # 1750 x 19264 log1p(1e4)
lab_df = pd.read_csv(OUT + "step2_subset_labels.csv")
labs = lab_df["Cell_type.refined"].astype(str).values
samples = lab_df["Sample"].astype(str).values
gene_syms = np.array(lab_df.columns)  # placeholder
# need gene symbols for step2 matrix columns: they are sf gene order
import sys
sys.path.insert(0, "/home/ubuntu/BioRSC/backbone/scFoundation/model")
sf_genes = pd.read_csv("/home/ubuntu/BioRSC/backbone/scFoundation/OS_scRNA_gene_index.19264.tsv", sep="\t").iloc[:, 0].astype(str).tolist()

td = pickle.load(open(GFD + "geneformer/token_dictionary_gc104M.pkl", "rb"))
gn = pickle.load(open(GFD + "geneformer/gene_name_id_dict_gc104M.pkl", "rb"))
gm = pickle.load(open(GFD + "geneformer/gene_median_dictionary_gc104M.pkl", "rb"))
CLS, EOS, PAD = td["<cls>"], td["<eos>"], td["<pad>"]
sym2tok = {}; sym2med = {}
for s, e in gn.items():
    t = td.get(e)
    if t is not None:
        sym2tok[s] = t; sym2med[s] = float(gm.get(e, 1.0))

def tokenize_row(i):
    s, e = X.indptr[i], X.indptr[i + 1]
    cols = X.indices[s:e]; vals = np.expm1(X.data[s:e]) / 1e4
    total = vals.sum()
    toks = []; norms = []
    for c, v in zip(cols, vals):
        t = sym2tok.get(sf_genes[c])
        if t is None: continue
        toks.append(t); norms.append(v / max(total, 1e-9) / sym2med[sf_genes[c]])
    order = np.argsort(-np.array(norms))
    return np.concatenate([[CLS], np.array(toks)[order][:4094], [EOS]])

t0 = time.time()
seqs = [tokenize_row(i) for i in range(X.shape[0])]
print("tokenized", f"{time.time()-t0:.0f}s", flush=True)

model = BertForMaskedLM.from_pretrained(GFD + "Geneformer-V2-104M").to(dev).eval()
cfg = model.config; hd = cfg.hidden_size // cfg.num_attention_heads
enc = model.bert.encoder.layer

def embed(idxs):
    out = []
    for b0 in range(0, len(idxs), 8):
        batch = [seqs[i] for i in idxs[b0:b0+8]]
        L = max(len(s) for s in batch)
        inp = np.full((len(batch), L), PAD, dtype=np.int64)
        mask = np.zeros((len(batch), L), dtype=np.int64)
        for r, s in enumerate(batch):
            inp[r, :len(s)] = s; mask[r, :len(s)] = 1
        with torch.no_grad():
            o = model.bert(input_ids=torch.tensor(inp).to(dev), attention_mask=torch.tensor(mask).to(dev))
        h = o.last_hidden_state
        out.append(torch.stack([h[r, 1:len(batch[r])-1, :].mean(0) for r in range(len(batch))]).float().cpu())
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
    return float(per.mean())

hs = []
for li, L in enumerate(enc):
    attn = L.attention.self
    for h in range(cfg.num_attention_heads):
        a, b = h*hd, (h+1)*hd
        sc = (attn.query.weight[a:b].pow(2).sum() + attn.key.weight[a:b].pow(2).sum()
              + attn.value.weight[a:b].pow(2).sum() + L.attention.output.dense.weight[:, a:b].pow(2).sum()).item()
        hs.append((sc, li, h))
hs.sort(); nh = len(hs)

def zzero(items):
    with torch.no_grad():
        for _, li, h in items:
            L = enc[li]; attn = L.attention.self
            a, b = h*hd, (h+1)*hd
            attn.query.weight[a:b] = 0; attn.key.weight[a:b] = 0; attn.value.weight[a:b] = 0
            L.attention.output.dense.weight[:, a:b] = 0

ref = {k: v.detach().clone() for k, v in model.state_dict().items()}
def restore(): model.load_state_dict(ref)

allidx = np.arange(len(seqs))
res = {}
C = embed(allidx)
res["base"] = score(C)
print("base", res["base"], flush=True)
rs = np.random.RandomState(123)
for name, pct in [("rand_head_50", 0.50), ("rand_head_90", 0.90)]:
    restore()
    zzero([hs[i] for i in rs.choice(nh, int(nh*pct), replace=False)])
    C = embed(allidx)
    res[name] = score(C)
    print(name, res[name], flush=True)
restore()
json.dump(res, open(OUT + "exp3b_gf_celltype.json", "w"), indent=2)
print("DONE", json.dumps(res, indent=1))

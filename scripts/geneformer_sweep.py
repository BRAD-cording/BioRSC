import sys, time, json, pickle
import numpy as np, pandas as pd, torch, scipy.sparse as sp
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from transformers import BertForMaskedLM

OUT = "/home/ubuntu/bior/work/"
GFD = "/home/ubuntu/bior/geneformer_hf/"
dev = torch.device("cuda")

# ---- dictionaries
td = pickle.load(open(GFD + "geneformer/token_dictionary_gc104M.pkl", "rb"))       # name/ensembl -> token id
gn = pickle.load(open(GFD + "geneformer/gene_name_id_dict_gc104M.pkl", "rb"))      # symbol -> ensembl
gm = pickle.load(open(GFD + "geneformer/gene_median_dictionary_gc104M.pkl", "rb")) # ensembl -> median
CLS, EOS, PAD = td["<cls>"], td["<eos>"], td["<pad>"]
print("vocab", len(td), "cls", CLS, "eos", EOS, flush=True)

# symbol -> (token_id, median)
sym2tok = {}; sym2med = {}
for s, e in gn.items():
    t = td.get(e)
    if t is not None:
        sym2tok[s] = t
        sym2med[s] = float(gm.get(e, 1.0))
print("symbols mapped", len(sym2tok), flush=True)

# ---- data (same 3650 cells as stepB)
d0 = np.load(OUT + "stepB_scf_embeddings.npz", allow_pickle=True)
sel = d0["idx"]; labs = d0["labels"].astype(str); typs = d0["types"].astype(str)
Xn = sp.load_npz(OUT + "norman_norm.npz")  # log1p(1e4*c/total), 111668 x 33694
d = np.load(OUT + "norman_gate1.npz", allow_pickle=True)
gene_syms = d["gene_symbols"].astype(str)
sym_col = {g: i for i, g in enumerate(gene_syms)}
print("subset", len(sel), flush=True)

def tokenize_cell(i):
    s, e = Xn.indptr[i], Xn.indptr[i + 1]
    cols = Xn.indices[s:e]; vals = np.expm1(Xn.data[s:e]) / 1e4  # ~ c/total
    total = vals.sum()
    toks = []; norms = []
    for c, v in zip(cols, vals):
        g = gene_syms[c]
        t = sym2tok.get(g)
        if t is None: continue
        n = v / max(total, 1e-9) / sym2med[g]
        toks.append(t); norms.append(n)
    order = np.argsort(-np.array(norms))
    toks = np.array(toks)[order][:4094]
    seq = np.concatenate([[CLS], toks, [EOS]])
    return seq

t0 = time.time()
seqs = [tokenize_cell(i) for i in sel]
lens = np.array([len(s) for s in seqs])
print("tokenized", f"{time.time()-t0:.0f}s", "maxlen", lens.max(), "meanlen", lens.mean(), flush=True)

model = BertForMaskedLM.from_pretrained(GFD + "Geneformer-V2-104M").to(dev).eval()
cfg = model.config
print("hidden", cfg.hidden_size, "layers", cfg.num_hidden_layers, "heads", cfg.num_attention_heads, flush=True)
nh = cfg.num_hidden_layers * cfg.num_attention_heads
hd = cfg.hidden_size // cfg.num_attention_heads
nch = cfg.num_hidden_layers * cfg.intermediate_size

def embed(idxs):
    out = []
    bs = 8
    for b0 in range(0, len(idxs), bs):
        batch = [seqs[i] for i in idxs[b0:b0+bs]]
        L = max(len(s) for s in batch)
        inp = np.full((len(batch), L), PAD, dtype=np.int64)
        mask = np.zeros((len(batch), L), dtype=np.int64)
        for r, s in enumerate(batch):
            inp[r, :len(s)] = s; mask[r, :len(s)] = 1
        with torch.no_grad():
            o = model.bert(input_ids=torch.tensor(inp).to(dev),
                           attention_mask=torch.tensor(mask).to(dev))
        h = o.last_hidden_state  # B L D
        # mean over non-cls, non-eos tokens: positions 1..len-2
        embs = []
        for r in range(len(batch)):
            ln = len(batch[r])
            embs.append(h[r, 1:ln-1, :].mean(0))
        out.append(torch.stack(embs).float().cpu())
    return torch.cat(out).numpy()

def score(Cemb, cv_seed=0):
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
    acc = float(per.mean())
    rng = np.random.RandomState(cv_seed); cls = np.unique(lp); bs = []
    for _ in range(500):
        c = rng.choice(cls, size=len(cls), replace=True)
        bs.append(float(per[np.isin(lp, c)].mean()))
    return acc, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

# importance scores for Bert layers
enc = model.bert.encoder.layer
head_scores = []; ffn_scores = []
for li, L in enumerate(enc):
    attn = L.attention.self
    for h in range(cfg.num_attention_heads):
        a, b = h*hd, (h+1)*hd
        sc = (attn.query.weight[a:b].pow(2).sum() + attn.key.weight[a:b].pow(2).sum()
              + attn.value.weight[a:b].pow(2).sum() + L.attention.output.dense.weight[:, a:b].pow(2).sum()).item()
        head_scores.append((sc, li, h))
    ffn = L.intermediate
    for c in range(cfg.intermediate_size):
        sc = (ffn.dense.weight[c].pow(2).sum() + L.output.dense.weight[:, c].pow(2).sum()).item()
        ffn_scores.append((sc, li, c))
head_scores.sort(); ffn_scores.sort()
print("heads", len(head_scores), "ffn chans", len(ffn_scores), flush=True)

def zero_heads(items):
  with torch.no_grad():
    for _, li, h in items:
        L = enc[li]; attn = L.attention.self
        a, b = h*hd, (h+1)*hd
        attn.query.weight[a:b] = 0; attn.key.weight[a:b] = 0; attn.value.weight[a:b] = 0
        L.attention.output.dense.weight[:, a:b] = 0
        if attn.query.bias is not None:
            attn.query.bias[a:b] = 0; attn.key.bias[a:b] = 0; attn.value.bias[a:b] = 0

def zero_ffn(items):
  with torch.no_grad():
    for _, li, c in items:
        L = enc[li]
        L.intermediate.dense.weight[c] = 0; L.intermediate.dense.bias[c] = 0
        L.output.dense.weight[:, c] = 0

ref = {k: v.detach().clone() for k, v in model.state_dict().items()}
def restore(): model.load_state_dict(ref)

CONDS = [("rand_head_50","head","rand",0.50),("rand_head_70","head","rand",0.70),
         ("rand_head_90","head","rand",0.90),("rand_ffn_50","ffn","rand",0.50),
         ("rand_ffn_70","ffn","rand",0.70),("rand_ffn_90","ffn","rand",0.90),
         ("mag_head_50","head","mag",0.50),("mag_head_70","head","mag",0.70),
         ("mag_ffn_50","ffn","mag",0.50),("mag_ffn_70","ffn","mag",0.70)]

res = {}
allidx = np.arange(len(sel))
t0 = time.time()
C = embed(allidx)
res["base"] = list(score(C))
print("base", res["base"], f"{time.time()-t0:.0f}s", flush=True)
np.save(OUT + "gf_base_emb.npy", C)

rs = np.random.RandomState(123)
for name, tgt, mode, pct in CONDS:
    restore()
    if tgt == "head":
        k = int(len(head_scores)*pct)
        zero_heads([head_scores[i] for i in (rs.choice(len(head_scores), k, replace=False) if mode=="rand" else range(k))])
    else:
        k = int(len(ffn_scores)*pct)
        zero_ffn([ffn_scores[i] for i in (rs.choice(len(ffn_scores), k, replace=False) if mode=="rand" else range(k))])
    C = embed(allidx)
    res[name] = list(score(C))
    print(name, res[name], f"{time.time()-t0:.0f}s", flush=True)
    np.save(OUT + f"gf_{name}.npy", C)

restore()
json.dump(res, open(OUT + "step3_gf_result.json", "w"), indent=2)
print("DONE", json.dumps(res, indent=1))

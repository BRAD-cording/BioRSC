import sys, time, json, pickle
import numpy as np, pandas as pd, torch, scipy.sparse as sp
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from transformers import BertForMaskedLM
sys.path.insert(0, "/home/ubuntu/BioRSC/backbone/scFoundation/model")
from load import load_model_frommmf, gatherData

OUT = "/home/ubuntu/bior/work/"
GFD = "/home/ubuntu/bior/geneformer_hf/"
SFDIR = "/home/ubuntu/BioRSC/backbone/scFoundation/"
dev = torch.device("cuda")
SEEDS = [101, 202, 303, 404, 505, 606, 707]

# ---------- shared perturbation subset ----------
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

res = {"gf_seed_exp": {}, "scf_seed_exp": {}, "gf_celltype": {}}

# ---------- Geneformer arm ----------
td = pickle.load(open(GFD + "geneformer/token_dictionary_gc104M.pkl", "rb"))
gn = pickle.load(open(GFD + "geneformer/gene_name_id_dict_gc104M.pkl", "rb"))
gm = pickle.load(open(GFD + "geneformer/gene_median_dictionary_gc104M.pkl", "rb"))
CLS, EOS, PAD = td["<cls>"], td["<eos>"], td["<pad>"]
sym2tok = {}; sym2med = {}
for s, e in gn.items():
    t = td.get(e)
    if t is not None:
        sym2tok[s] = t; sym2med[s] = float(gm.get(e, 1.0))

def tokenize_cell(i):
    s, e = Xn.indptr[i], Xn.indptr[i + 1]
    cols = Xn.indices[s:e]; vals = np.expm1(Xn.data[s:e]) / 1e4
    total = vals.sum()
    toks = []; norms = []
    for c, v in zip(cols, vals):
        t = sym2tok.get(gene_syms[c])
        if t is None: continue
        toks.append(t); norms.append(v / max(total, 1e-9) / sym2med[gene_syms[c]])
    order = np.argsort(-np.array(norms))
    return np.concatenate([[CLS], np.array(toks)[order][:4094], [EOS]])

t0 = time.time()
seqs = [tokenize_cell(i) for i in sel]
print("gf tokenized", f"{time.time()-t0:.0f}s", flush=True)
gf = BertForMaskedLM.from_pretrained(GFD + "Geneformer-V2-104M").to(dev).eval()
cfg = gf.config; hd = cfg.hidden_size // cfg.num_attention_heads
genc = gf.bert.encoder.layer

def gf_embed(idxs):
    out = []
    for b0 in range(0, len(idxs), 8):
        batch = [seqs[i] for i in idxs[b0:b0+8]]
        L = max(len(s) for s in batch)
        inp = np.full((len(batch), L), PAD, dtype=np.int64)
        mask = np.zeros((len(batch), L), dtype=np.int64)
        for r, s in enumerate(batch):
            inp[r, :len(s)] = s; mask[r, :len(s)] = 1
        with torch.no_grad():
            o = gf.bert(input_ids=torch.tensor(inp).to(dev), attention_mask=torch.tensor(mask).to(dev))
        h = o.last_hidden_state
        out.append(torch.stack([h[r, 1:len(batch[r])-1, :].mean(0) for r in range(len(batch))]).float().cpu())
    return torch.cat(out).numpy()

ghs = []
for li, L in enumerate(genc):
    attn = L.attention.self
    for h in range(cfg.num_attention_heads):
        a, b = h*hd, (h+1)*hd
        sc = (attn.query.weight[a:b].pow(2).sum() + attn.key.weight[a:b].pow(2).sum()
              + attn.value.weight[a:b].pow(2).sum() + L.attention.output.dense.weight[:, a:b].pow(2).sum()).item()
        ghs.append((sc, li, h))
ghs.sort(); gnh = len(ghs)
gref = {k: v.detach().clone() for k, v in gf.state_dict().items()}
def gzero(items):
    with torch.no_grad():
        for _, li, h in items:
            L = genc[li]; attn = L.attention.self
            a, b = h*hd, (h+1)*hd
            attn.query.weight[a:b] = 0; attn.key.weight[a:b] = 0; attn.value.weight[a:b] = 0
            L.attention.output.dense.weight[:, a:b] = 0
def grestore(): gf.load_state_dict(gref)

allidx = np.arange(len(sel))
for s in SEEDS:
    grestore()
    res["gf_seed_exp"][f"base_s{s}"] = score_pert(gf_embed(allidx), s)
    print(f"gf base_s{s}", res["gf_seed_exp"][f"base_s{s}"], flush=True)
    for name, pct in [("rand_head_50", 0.50), ("rand_head_70", 0.70), ("rand_head_90", 0.90)]:
        grestore()
        rs = np.random.RandomState(s)
        gzero([ghs[i] for i in rs.choice(gnh, int(gnh*pct), replace=False)])
        res["gf_seed_exp"][f"{name}_s{s}"] = score_pert(gf_embed(allidx), s)
        print(f"gf {name}_s{s}", res["gf_seed_exp"][f"{name}_s{s}"], flush=True)
grestore()
json.dump(res, open(OUT + "exp1_gpu_part1.json", "w"), indent=2)
print("PART1 DONE", flush=True)

# ---------- scFoundation arm ----------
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

shs = []; sfs = []
for li, L in enumerate(slayers):
    Wqkv = L.self_attn.in_proj_weight.data; Wo = L.self_attn.out_proj.weight.data
    for h in range(12):
        a, b = h*64, (h+1)*64
        sc = (Wqkv[a:b].pow(2).sum() + Wqkv[768+a:768+b].pow(2).sum() + Wqkv[1536+a:1536+b].pow(2).sum() + Wo[:, a:b].pow(2).sum()).item()
        shs.append((sc, li, h))
    W1 = L.linear1.weight.data; W2 = L.linear2.weight.data
    for c in range(W1.shape[0]):
        sc = (W1[c].pow(2).sum() + W2[:, c].pow(2).sum()).item()
        sfs.append((sc, li, c))
shs.sort(); sfs.sort(); shn, sfn = len(shs), len(sfs)

def szero_h(items):
    with torch.no_grad():
        for _, li, h in items:
            L = slayers[li]; W = L.self_attn.in_proj_weight.data
            a, b = h*64, (h+1)*64
            W[a:b] = 0; W[768+a:768+b] = 0; W[1536+a:1536+b] = 0
            bb = L.self_attn.in_proj_bias.data
            bb[a:b] = 0; bb[768+a:768+b] = 0; bb[1536+a:1536+b] = 0
            L.self_attn.out_proj.weight.data[:, a:b] = 0
def szero_f(items):
    with torch.no_grad():
        for _, li, c in items:
            L = slayers[li]
            L.linear1.weight.data[c] = 0; L.linear1.bias.data[c] = 0; L.linear2.weight.data[:, c] = 0
sref = {k: v.detach().clone() for k, v in sfm.state_dict().items()}
def srestore(): sfm.load_state_dict(sref)

for s in SEEDS:
    srestore()
    res["scf_seed_exp"][f"base_s{s}"] = score_pert(sf_embed(allidx), s)
    print(f"scf base_s{s}", res["scf_seed_exp"][f"base_s{s}"], flush=True)
    rs = np.random.RandomState(s)
    for name, tgt, pct in [("rand_head_70", "head", 0.70), ("rand_head_90", "head", 0.90)]:
        srestore()
        if tgt == "head":
            szero_h([shs[i] for i in rs.choice(shn, int(shn*pct), replace=False)])
        C = sf_embed(allidx)
        res["scf_seed_exp"][f"{name}_s{s}"] = score_pert(C, s)
        print(f"scf {name}_s{s}", res["scf_seed_exp"][f"{name}_s{s}"], flush=True)
    srestore()
    szero_f([sfs[i] for i in range(int(sfn*0.70))])
    C = sf_embed(allidx)
    res["scf_seed_exp"][f"mag_ffn_70_s{s}"] = score_pert(C, s)
    print(f"scf mag_ffn_70_s{s}", res["scf_seed_exp"][f"mag_ffn_70_s{s}"], flush=True)
srestore()
json.dump(res, open(OUT + "exp1_gpu_result.json", "w"), indent=2)
print("DONE", flush=True)

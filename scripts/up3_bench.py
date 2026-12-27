import sys, time, pickle, json
import numpy as np, pandas as pd, torch, scipy.sparse as sp
sys.path.insert(0, "/home/ubuntu/BioRSC/backbone/scFoundation/model")
from load import load_model_frommmf, gatherData

OUT = "/home/ubuntu/bior/work/"
GFD = "/home/ubuntu/bior/geneformer_hf/"
SFDIR = "/home/ubuntu/BioRSC/backbone/scFoundation/"
dev = torch.device("cuda")

X = sp.load_npz(OUT + "exp4_kras_matrix.npz")
lab_df = pd.read_csv(OUT + "exp4_subset_labels.csv")
labs = lab_df["label"].astype(str).values
genes = pd.read_csv("/home/ubuntu/bior/data/gse161824/GSE161824_A549_KRAS.rawcounts.genes.csv.gz", header=None)[0].astype(str).tolist()
print("X", X.shape, "nnz", X.nnz, "nnz/cell min/med/max", np.diff(X.indptr).min(), np.median(np.diff(X.indptr)), np.diff(X.indptr).max(), flush=True)
import collections
c = collections.Counter(labs)
print("classes", len(c), "sizes", sorted(set(c.values())), "chance", 1.0/len(c), flush=True)

# gene mapping for scf
gl = pd.read_csv(SFDIR + "OS_scRNA_gene_index.19264.tsv", sep="\t")
sf_genes = gl.iloc[:, 0].astype(str).tolist(); sf_idx = {g: i for i, g in enumerate(sf_genes)}
rows, cols = [], []
for i, g in enumerate(genes):
    j = sf_idx.get(g)
    if j is not None: rows.append(i); cols.append(j)
P = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (cols, rows)), shape=(len(sf_genes), len(genes)))
X2 = (P @ X.T).T.tocsr()
nnz2 = np.diff(X2.indptr)
print("mapped genes", len(rows), "X2 nnz/cell min/med/max", nnz2.min(), np.median(nnz2), nnz2.max(), flush=True)

# ---- GF tokenize timing ----
td = pickle.load(open(GFD + "geneformer/token_dictionary_gc104M.pkl", "rb"))
gn = pickle.load(open(GFD + "geneformer/gene_name_id_dict_gc104M.pkl", "rb"))
gm = pickle.load(open(GFD + "geneformer/gene_median_dictionary_gc104M.pkl", "rb"))
CLS, EOS, PAD = td["<cls>"], td["<eos>"], td["<pad>"]
sym2tok = {}; sym2med = {}
for s, e in gn.items():
    t = td.get(e)
    if t is not None:
        sym2tok[s] = t; sym2med[s] = float(gm.get(e, 1.0))
print("gf vocab maps", len(sym2tok), flush=True)

def tok_row(i):
    s, e = X.indptr[i], X.indptr[i + 1]
    cols = X.indices[s:e]; vals = np.expm1(X.data[s:e]) / 1e4
    total = vals.sum()
    toks = []; norms = []
    for cc, v in zip(cols, vals):
        t = sym2tok.get(genes[cc])
        if t is None: continue
        toks.append(t); norms.append(v / max(total, 1e-9) / sym2med[genes[cc]])
    order = np.argsort(-np.array(norms))
    return np.concatenate([[CLS], np.array(toks)[order][:4094], [EOS]])

t0 = time.time()
seqs = [tok_row(i) for i in range(X.shape[0])]
print("gf tokenized", round(time.time()-t0, 1), "s; len min/med/max", min(len(s) for s in seqs), int(np.median([len(s) for s in seqs])), max(len(s) for s in seqs), flush=True)

from transformers import BertForMaskedLM
gf = BertForMaskedLM.from_pretrained(GFD + "Geneformer-V2-104M").to(dev).eval()
print("gf loaded", flush=True)

def gf_embed(idxs, bs=8):
    out = []
    for b0 in range(0, len(idxs), bs):
        batch = [seqs[i] for i in idxs[b0:b0+bs]]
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

t0 = time.time(); e = gf_embed(list(range(16)), 8); print("GF 16 cells bs8", round(time.time()-t0, 1), "s", e.shape, flush=True)
t0 = time.time(); e = gf_embed(list(range(16)), 4); print("GF 16 cells bs4", round(time.time()-t0, 1), "s", flush=True)
torch.cuda.empty_cache()

# ---- SCF timing ----
sfm, sfcfg = load_model_frommmf("/home/ubuntu/bior/scfoundation_hf/models.ckpt", key="cell")
sfm.eval(); pad_id = sfcfg["pad_token_id"]
ids_all = torch.arange(19266, device=dev).unsqueeze(0)
n_sf = len(sf_genes)
print("scf loaded; pad_id", pad_id, flush=True)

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

t0 = time.time(); e = sf_embed(list(range(8))); print("SCF 8 cells", round(time.time()-t0, 1), "s", e.shape, flush=True)
t0 = time.time(); e = sf_embed(list(range(8, 16))); print("SCF 8 cells again", round(time.time()-t0, 1), "s", flush=True)
print("BENCH DONE", flush=True)

import os, pickle, json
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from scipy import sparse as sp
from transformers import AutoModelForMaskedLM

OUT = "/home/ubuntu/bior/work/"
GF = "/home/ubuntu/bior/geneformer_hf/"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device", DEV, flush=True)

d = np.load(OUT + "norman_gate1.npz", allow_pickle=True)
delta = d["delta"].astype(np.float32)
pert = [str(x) for x in d["pert_genes"]]
gene_ids = d["gene_ids"].astype(str)
sym2ens = pickle.load(open(GF + "geneformer/gene_name_id_dict_gc104M.pkl", "rb"))
tok = pickle.load(open(GF + "geneformer/token_dictionary_gc104M.pkl", "rb"))
med = pickle.load(open(GF + "geneformer/gene_median_dictionary_gc104M.pkl", "rb"))

# --- perturbations mapped to token ids
p_ids, keep = [], []
for i, g in enumerate(pert):
    e = sym2ens.get(g); t = tok.get(e) if e else None
    if t is not None:
        keep.append(i); p_ids.append(int(t))
keep = np.array(keep)
delta_k = delta[keep]
pert_k = [pert[i] for i in keep]
print("perturbations mapped", len(keep), flush=True)

# --- load model
model = AutoModelForMaskedLM.from_pretrained(GF + "Geneformer-V2-104M", local_files_only=True).to(DEV).eval()
W = model.bert.embeddings.word_embeddings.weight.detach().cpu().numpy()
E = torch.tensor(np.stack([W[t] for t in p_ids]), dtype=torch.float32).to(DEV)
print("E", E.shape, flush=True)

# --- tokenize a sample of control cells -> CLS embeddings
ci = pd.read_csv("/home/ubuntu/bior/data/norman/GSE133344_filtered_cell_identities.csv.gz")
barcodes = pd.read_csv("/home/ubuntu/bior/data/norman/GSE133344_filtered_barcodes.tsv.gz", header=None)[0].values
bc2idx = pd.Series(np.arange(len(barcodes)), index=barcodes)
ci = ci[ci["cell_barcode"].isin(bc2idx.index)].copy()
ci["idx"] = bc2idx.reindex(ci["cell_barcode"]).values

def cls_of(v):
    base = str(v).split("__")[0]
    toks = [t for t in base.split("_") if t]
    g = [t for t in toks if not t.lower().startswith("negctrl")]
    if len(g) == 0: return "ctrl"
    if len(set(g)) == 1: return "single"
    return "multi"

ptype = ci["guide_identity"].map(cls_of)
ctrl_idx = ci.loc[ptype == "ctrl", "idx"].values
rng = np.random.RandomState(0)
n_ctrl = min(2000, len(ctrl_idx))
sample_ctrl = rng.choice(ctrl_idx, size=n_ctrl, replace=False)
print("control sample", n_ctrl, flush=True)

X = sp.load_npz(OUT + "norman_norm.npz")
med_arr = np.array([med.get(g, np.nan) for g in gene_ids], dtype=np.float32)
tok_arr = np.array([tok.get(g, -1) for g in gene_ids], dtype=np.int64)

MAXLEN = 512
seqs = []
for i in sample_ctrl:
    s, e = X.indptr[i], X.indptr[i + 1]
    cols = X.indices[s:e]
    dat = X.data[s:e]
    c = np.expm1(dat)
    m = med_arr[cols]
    ok = np.isfinite(m) & (m > 0) & (c > 0) & (tok_arr[cols] >= 0)
    if not ok.any():
        seqs.append([2]); continue
    score = c[ok] / m[ok]
    order = np.argsort(-score)[:MAXLEN]
    ids = tok_arr[cols[ok]][order].tolist()
    seqs.append([2] + ids)
print("tokenized", len(seqs), "mean len", np.mean([len(s) for s in seqs]), flush=True)

def embed(seqs, bs=16):
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(seqs), bs):
            batch = seqs[i:i + bs]
            L = max(len(x) for x in batch)
            ids = torch.zeros((len(batch), L), dtype=torch.long)
            msk = torch.zeros((len(batch), L), dtype=torch.long)
            for j, s in enumerate(batch):
                ids[j, :len(s)] = torch.tensor(s); msk[j, :len(s)] = 1
            z = model.bert(input_ids=ids.to(DEV), attention_mask=msk.to(DEV)).last_hidden_state[:, 0]
            out.append(z.float().cpu())
    return torch.cat(out)

C = embed(seqs)
print("C", C.shape, flush=True)
torch.save({"C": C, "E": E.cpu(), "delta": torch.from_numpy(delta_k)}, OUT + "gate1_adapter_feats.pt")

# ---------------- adapter: conditioned MLP (PertAdapt-style: z = LN(c)+LN(e_p)) --------
class Adapter(nn.Module):
    def __init__(self, d=768, h=1024, out=delta_k.shape[1]):
        super().__init__()
        self.ln_c = nn.LayerNorm(d); self.ln_e = nn.LayerNorm(d)
        self.net = nn.Sequential(
            nn.Linear(d, h), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(h, h), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(h, out))
    def forward(self, c, e):
        z = self.ln_c(c) + self.ln_e(e)
        return self.net(z)

Y = torch.from_numpy(delta_k).to(DEV)
folds = np.array_split(np.random.RandomState(1).permutation(len(pert_k)), 5)

def pcc(a, b):
    a = a - a.mean(-1, keepdims=True); b = b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)

def metrics(P, T):
    P = P; T = T
    pccs = pcc(P, T)
    ov = []
    for i in range(len(P)):
        a = set(np.argsort(-np.abs(P[i]))[:50]); b = set(np.argsort(-np.abs(T[i]))[:50])
        ov.append(len(a & b) / 50)
    center = T - T.mean(0, keepdims=True)
    pc = pcc(P - P.mean(0, keepdims=True), center) if center.std() > 0 else np.zeros(1)
    mse = float(((P - T) ** 2).mean())
    mse0 = float((T ** 2).mean())
    # discrimination within this batch
    disc = []
    for i in range(len(P)):
        cc = pcc(P[i:i+1], T)[0]
        disc.append(int(np.argmax(cc) == i))
    return dict(pcc=float(pccs.mean()), overlap50=float(np.mean(ov)),
                pcc_centered=float(np.mean(pc)), mse=mse, mse_zero=mse0,
                disc_top1=float(np.mean(disc)))

results = {"folds": [], "n": len(pert_k)}
allP, allT = [], []
for fi, va in enumerate(folds):
    tr = np.setdiff1d(np.arange(len(pert_k)), va)
    torch.manual_seed(0)
    m = Adapter().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
    best = None; best_state = None
    for ep in range(300):
        m.train()
        # random control context per perturbation
        cidx = torch.randint(0, C.shape[0], (len(tr),))
        c = C[cidx].to(DEV); e = E[tr]
        pred = m(c, e)
        tgt = Y[tr]
        loss_all = ((pred - tgt) ** 2).mean()
        # adaptive loss: top-20 |delta| genes per perturbation
        idx = tgt.abs().topk(20, dim=1).indices
        loss_de = ((pred.gather(1, idx) - tgt.gather(1, idx)) ** 2).mean()
        loss = 0.5 * loss_all + 0.5 * loss_de
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 10 == 0 or ep == 299:
            m.eval()
            with torch.no_grad():
                Pv = m(C[:min(200, C.shape[0])].mean(0, keepdim=True).expand(len(va), -1).to(DEV), E[va]).cpu().numpy()
                Tv = delta_k[va]
                sc = float(pcc(Pv, Tv).mean())
                if best is None or sc > best:
                    best = sc; best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}; bestP = Pv
    m.load_state_dict(best_state); m.eval()
    with torch.no_grad():
        cm = C[:min(200, C.shape[0])].mean(0, keepdim=True).expand(len(va), -1).to(DEV)
        Pv = m(cm, E[va]).cpu().numpy()
    results["folds"].append({"fold": fi, **metrics(Pv, delta_k[va])})
    allP.append(Pv); allT.append(delta_k[va])
    print("fold", fi, results["folds"][-1], flush=True)

allP = np.concatenate(allP); allT = np.concatenate(allT)
results["overall"] = metrics(allP, allT)
print(json.dumps(results["overall"], indent=2), flush=True)
json.dump(results, open(OUT + "gate1_adapter_result.json", "w"), indent=2)
print("saved gate1_adapter_result.json")

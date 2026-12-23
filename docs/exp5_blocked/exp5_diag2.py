"""CLS vs mean-pool experiment: is the CLS pathway degenerate or just weak?"""
import sys, types, json, time
_st = types.ModuleType("torchtext"); _sv = types.ModuleType("torchtext.vocab")
class _V:
    def __init__(self, *a, **k): pass
_sv.Vocab = _V; _st.vocab = _sv
sys.modules["torchtext"] = _st; sys.modules["torchtext.vocab"] = _sv

import numpy as np, torch, scipy.sparse as sp
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold

OUT = "/home/ubuntu/bior/work/"; CKPT = "/home/ubuntu/bior/scgpt_ckpt/"
import scgpt
from scgpt.model import TransformerModel
from scgpt.utils import load_pretrained
from scgpt.data_collator import DataCollator
dev = torch.device("cuda")

vocab = json.load(open(CKPT + "vocab.json"))
cfg = json.load(open(CKPT + "args.json"))
pad_id = vocab["<pad>"]; cls_id = vocab["<cls>"]
model = TransformerModel(ntoken=len(vocab), d_model=cfg["embsize"], nhead=cfg["nheads"],
    d_hid=cfg["d_hid"], nlayers=cfg["nlayers"], nlayers_cls=cfg["n_layers_cls"], n_cls=1,
    vocab=vocab, dropout=cfg["dropout"], pad_token=cfg["pad_token"], pad_value=cfg["pad_value"],
    do_mvc=True, use_fast_transformer=False, pre_norm=False)
load_pretrained(model, torch.load(CKPT + "best_model.pt", map_location="cpu"), verbose=False)
model.to(dev).eval()

d0 = np.load(OUT + "stepB_scf_embeddings.npz", allow_pickle=True)
sel = d0["idx"]; labs = d0["labels"].astype(str); typs = d0["types"].astype(str)
d = np.load(OUT + "norman_gate1.npz", allow_pickle=True)
our_syms = d["gene_symbols"].astype(str).tolist()
X = sp.load_npz(OUT + "norman_norm.npz")
gene_ids = np.array([vocab.get(g, -1) for g in our_syms], dtype=np.int64)
keep = gene_ids >= 0
Xv = X[:, keep].tocsr(); gidv = gene_ids[keep]

collator = DataCollator(do_padding=True, pad_token_id=pad_id, pad_value=cfg["pad_value"],
    do_mlm=False, do_binning=True, max_length=1200, sampling=True, keep_first_n_tokens=1)
Xcsc = Xv.tocsr()
RAW = []  # raw per-cell (genes, values); collator mutates, so rebuild examples each call
for i in range(len(sel)):
    r = Xcsc[int(sel[i])]
    nz = r.nonzero()[0]
    RAW.append((gidv[nz], r.data.astype(np.float32)))

def build_examples():
    ex = []
    for genes, values in RAW:
        g = np.insert(genes, 0, cls_id)
        v = np.insert(values, 0, np.float32(cfg["pad_value"]))
        ex.append({"genes": torch.from_numpy(g).long(), "expressions": torch.from_numpy(v).float()})
    return ex

def encode(fp16, pool):
    torch.manual_seed(0); np.random.seed(0)  # deterministic binning+samplers per call
    examples = build_examples()
    outs = []
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=fp16, dtype=torch.float16):
        for s in range(0, len(examples), 64):
            dd = collator(examples[s:s+64])
            src = dd["gene"].to(dev); expr = dd["expr"].to(dev)
            mask = src.eq(pad_id)
            emb = model._encode(src, expr, src_key_padding_mask=mask).float()
            if pool == "cls":
                outs.append(emb[:, 0, :])
            else:  # mean over non-pad positions
                m = (~mask).float().unsqueeze(-1)
                outs.append((emb * m).sum(1) / m.sum(1))
    E = torch.cat(outs).cpu().numpy()
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
    return E

def quick_probe(E, seed=123):
    Z = StandardScaler().fit_transform(E)
    Z = PCA(n_components=256, random_state=0).fit_transform(Z).astype(np.float32)
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    Zp, lp = Z[typs == "pert"], labs[typs == "pert"]
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    per = np.zeros(len(lp), dtype=bool)
    for tr, te in skf.split(Zp, lp):
        cc = sorted(set(lp[tr]))
        M = np.stack([Zp[tr][lp[tr] == c].mean(0) for c in cc])
        M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
        per[te] = (np.array(cc)[(Zp[te] @ M.T).argmax(1)] == lp[te])
    return float(per.mean())

def cosstat(E):
    s = np.random.RandomState(0).choice(len(E), 1000, replace=False)
    A = E[s]; A = A / np.linalg.norm(A, axis=1, keepdims=True)
    C = A @ A.T; iu = np.triu_indices(1000, 1)
    return C[iu].mean()

for fp16 in (False, True):
    for pool in ("cls", "mean"):
        t0 = time.time()
        E = encode(fp16, pool)
        acc = quick_probe(E)
        print(f"fp16={fp16} pool={pool}: acc={acc:.4f} cos_mean={cosstat(E):.5f} ({time.time()-t0:.0f}s)", flush=True)

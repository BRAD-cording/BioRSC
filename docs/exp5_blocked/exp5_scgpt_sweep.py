"""exp5: scGPT weight-ablation sweep (third model arm).
Protocol mirrors /home/ubuntu/bior/work/compress_sweep.py exactly
(probe: StandardScaler->PCA256->L2->nearest-centroid, StratifiedKFold(5, shuffle, 123),
500x class bootstrap rng seed 0, percentile 2.5/97.5).
scGPT embedding path follows official scgpt.tasks.cell_emb.get_batch_cell_embeddings:
<cls> token at front, per-cell quantile binning (n_bins=51) of expression values,
max_length=1200 with sampling, CLS-position output embedding, L2-normalized at the end.
"""
import sys, types, json, time, traceback

# --- stub torchtext (binary incompatible with torch 2.6; scGPT only needs it for
# --- torchtext.vocab.Vocab in the tokenizer, which the embedding path does not use)
_st = types.ModuleType("torchtext"); _sv = types.ModuleType("torchtext.vocab")
class _Vocab:
    def __init__(self, *a, **k): pass
_sv.Vocab = _Vocab; _st.vocab = _sv
sys.modules["torchtext"] = _st; sys.modules["torchtext.vocab"] = _sv

import numpy as np
import pandas as pd
import torch
import scipy.sparse as sp
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

import scgpt
from scgpt.model import TransformerModel
from scgpt.utils import load_pretrained
from scgpt.data_collator import DataCollator

OUT = "/home/ubuntu/bior/work/"
CKPT = "/home/ubuntu/bior/scgpt_ckpt/"
dev = torch.device("cuda")

def log(msg):
    print(msg, flush=True)

log(f"scgpt from {scgpt.__file__}")
log(f"torch {torch.__version__} cuda {torch.cuda.is_available()} device {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

# ---------------- model ----------------
vocab = json.load(open(CKPT + "vocab.json"))
cfg = json.load(open(CKPT + "args.json"))
PAD_TOKEN = cfg["pad_token"]; CLS_TOK = "<cls>"
pad_id = vocab[PAD_TOKEN]; cls_id = vocab[CLS_TOK]
log(f"vocab size {len(vocab)} pad_id {pad_id} cls_id {cls_id}")
log(f"args: embsize {cfg['embsize']} nheads {cfg['nheads']} d_hid {cfg['d_hid']} nlayers {cfg['nlayers']} n_layers_cls {cfg['n_layers_cls']} dropout {cfg['dropout']} pad_value {cfg['pad_value']} input_emb_style {cfg.get('input_emb_style')}")

model = TransformerModel(
    ntoken=len(vocab),
    d_model=cfg["embsize"],
    nhead=cfg["nheads"],
    d_hid=cfg["d_hid"],
    nlayers=cfg["nlayers"],
    nlayers_cls=cfg["n_layers_cls"],
    n_cls=1,
    vocab=vocab,
    dropout=cfg["dropout"],
    pad_token=PAD_TOKEN,
    pad_value=cfg["pad_value"],
    do_mvc=True,
    do_dab=False,
    use_batch_labels=False,
    domain_spec_batchnorm=False,
    explicit_zero_prob=False,
    use_fast_transformer=False,
    pre_norm=False,
)
ckpt = torch.load(CKPT + "best_model.pt", map_location="cpu")
load_pretrained(model, ckpt, verbose=True)
model.to(dev); model.eval()

# --- module structure inspection (documented for the methods note) ---
names = [n for n, _ in model.named_modules()]
layer0 = [n for n in names if n.startswith("transformer_encoder.layers.0")]
log("transformer_encoder.layers.0 modules:")
for n in layer0: log("  " + n)
n_attn = sum(1 for n in names if n.endswith("self_attn"))
n_lin1 = sum(1 for n in names if n.endswith("linear1"))
log(f"counts: self_attn modules={n_attn}, linear1 modules={n_lin1}, total modules={len(names)}")
# sanity of surgery paths
_w = model.transformer_encoder.layers[0].self_attn.in_proj_weight
assert _w.shape == (1536, 512), _w.shape
_o = model.transformer_encoder.layers[0].self_attn.out_proj.weight
assert _o.shape == (512, 512), _o.shape
_l1 = model.transformer_encoder.layers[0].linear1.weight
_l2 = model.transformer_encoder.layers[0].linear2.weight
assert _l1.shape == (512, 512) and _l2.shape == (512, 512)
log("surgery paths verified: transformer_encoder.layers.{li}.self_attn.in_proj_weight (Q rows 0:512, K 512:1024, V 1024:1536; head h slice h*64:(h+1)*64), .self_attn.out_proj.weight cols, .linear1.weight rows / .linear1.bias / .linear2.weight cols")

# ---------------- data ----------------
d0 = np.load(OUT + "stepB_scf_embeddings.npz", allow_pickle=True)
sel = d0["idx"]; labs = d0["labels"].astype(str); typs = d0["types"].astype(str)
log(f"subset {len(sel)}; pert {(typs == 'pert').sum()}")

d = np.load(OUT + "norman_gate1.npz", allow_pickle=True)
our_syms = d["gene_symbols"].astype(str).tolist()
X = sp.load_npz(OUT + "norman_norm.npz")
assert X.shape[1] == len(our_syms), (X.shape, len(our_syms))  # cells x genes

# gene match to scGPT vocab (official: keep only genes with id >= 0)
gene_ids = np.array([vocab.get(g, -1) for g in our_syms], dtype=np.int64)
keep = gene_ids >= 0
log(f"gene vocab match: {keep.sum()}/{len(our_syms)} genes in scGPT vocab")
Xv = X[:, keep].tocsr()
gidv = gene_ids[keep]

# ---------------- tokenization (official convention, done once; weight-independent) ----------------
MAXLEN = 1200
torch.manual_seed(0); np.random.seed(0)  # seeding _digitize 'both' randomness and randperm sampling

collator = DataCollator(
    do_padding=True, pad_token_id=pad_id, pad_value=cfg["pad_value"],
    do_mlm=False, do_binning=True, max_length=MAXLEN,
    sampling=True, keep_first_n_tokens=1,
)

# pre-build per-cell examples in dataset order, then collate per batch of 64
# (mirrors official DataLoader: SequentialSampler over cells, batch collation)
t0 = time.time()
examples = []
zero_cells = 0
Xcsc = Xv.tocsr()
for i in range(len(sel)):
    r = Xcsc[int(sel[i])]
    nz = r.nonzero()[0]
    if len(nz) == 0: zero_cells += 1
    genes = gidv[nz]
    values = r.data.astype(np.float32)
    genes = np.insert(genes, 0, cls_id)
    values = np.insert(values, 0, np.float32(cfg["pad_value"]))
    examples.append({"genes": torch.from_numpy(genes).long(),
                     "expressions": torch.from_numpy(values).float()})
log(f"tokenized {len(examples)} cells in {time.time()-t0:.0f}s; all-zero cells: {zero_cells}")

BS = 64
def iter_batches():
    for s in range(0, len(examples), BS):
        yield collator(examples[s:s+BS])

def embed():
    outs = []
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
        for dd in iter_batches():
            src = dd["gene"].to(dev)
            expr = dd["expr"].to(dev)
            mask = src.eq(pad_id)
            emb = model._encode(src, expr, src_key_padding_mask=mask)
            outs.append(emb[:, 0, :].float().cpu())
    E = torch.cat(outs).numpy()
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)  # official final L2 norm
    return E

# ---------------- evaluation (identical to compress_sweep.score, cv_seed=123) ----------------
def score(Cemb, seed=123):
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

def logistic_score(Cemb, seed=123):
    Z = StandardScaler().fit_transform(Cemb)
    Z = PCA(n_components=256, random_state=0).fit_transform(Z).astype(np.float32)
    Zp, lp = Z[typs == "pert"], labs[typs == "pert"]
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    per = np.zeros(len(lp), dtype=bool)
    for tr, te in skf.split(Zp, lp):
        clf = LogisticRegression(max_iter=2000)
        clf.fit(Zp[tr], lp[tr])
        per[te] = clf.predict(Zp[te]) == lp[te]
    return float(per.mean())

# ---------------- importance scoring (mirror compress_sweep) ----------------
layers = model.transformer_encoder.layers
head_scores = []; ffn_scores = []
for li, L in enumerate(layers):
    W = L.self_attn.in_proj_weight.data; Wo = L.self_attn.out_proj.weight.data
    for h in range(8):  # nhead=8, head_dim=64
        a, b = h * 64, (h + 1) * 64
        sc = (W[a:b].pow(2).sum() + W[512+a:512+b].pow(2).sum() + W[1024+a:1024+b].pow(2).sum() + Wo[:, a:b].pow(2).sum()).item()
        head_scores.append((sc, li, h))
    W1 = L.linear1.weight.data; W2 = L.linear2.weight.data
    for c in range(W1.shape[0]):
        sc = (W1[c].pow(2).sum() + W2[:, c].pow(2).sum()).item()
        ffn_scores.append((sc, li, c))
head_scores.sort(); ffn_scores.sort()
nh, nch = len(head_scores), len(ffn_scores)
log(f"heads {nh} ({nh//8} layers x 8), ffn channels {nch} ({nch//12} per layer)")

def zero_heads(items):
    with torch.no_grad():
        for _, li, h in items:
            L = layers[li]
            W = L.self_attn.in_proj_weight.data
            a, b = h * 64, (h + 1) * 64
            W[a:b] = 0; W[512+a:512+b] = 0; W[1024+a:1024+b] = 0
            bb = L.self_attn.in_proj_bias.data
            bb[a:b] = 0; bb[512+a:512+b] = 0; bb[1024+a:1024+b] = 0
            L.self_attn.out_proj.weight.data[:, a:b] = 0

def zero_ffn(items):
    with torch.no_grad():
        for _, li, c in items:
            L = layers[li]
            L.linear1.weight.data[c] = 0; L.linear1.bias.data[c] = 0
            L.linear2.weight.data[:, c] = 0

ref = {k: v.detach().clone() for k, v in model.state_dict().items()}
def restore():
    model.load_state_dict(ref)

# ---------------- sweep ----------------
res = {}
t0 = time.time()
C = embed()
acc, lo, hi = score(C)
res["base"] = [acc, lo, hi]
log(f"base {res['base']} ({time.time()-t0:.0f}s)")
np.save(OUT + "exp5_emb_base.npy", C)
if not (0.005 <= acc <= 0.40):
    log(f"SANITY ANCHOR FAIL: base acc {acc} outside plausible range — aborting before sweep")
    json.dump(res, open(OUT + "exp5_scgpt_result_partial.json", "w"), indent=2)
    sys.exit(1)
log("SANITY ANCHOR OK (0.01-0.30 window, lenient gate 0.005-0.40)")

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

emb_cache = {"base": C}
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
    C = embed()
    res[name] = list(score(C))
    log(f"{name} {res[name]} ({time.time()-t0:.0f}s)")
    np.save(OUT + f"exp5_emb_{name}.npy", C)
    emb_cache[name] = C

restore()

# logistic strong probe: base + rand_head_50/70/90 + mag_ffn_70
lg = {}
for name in ["base", "rand_head_50", "rand_head_70", "rand_head_90", "mag_ffn_70"]:
    t0 = time.time()
    lg[name] = logistic_score(emb_cache[name])
    log(f"logistic {name} {lg[name]:.4f} ({time.time()-t0:.0f}s)")

res["logistic"] = lg
json.dump(res, open(OUT + "exp5_scgpt_result.json", "w"), indent=2)
log("DONE " + json.dumps(res, indent=1))

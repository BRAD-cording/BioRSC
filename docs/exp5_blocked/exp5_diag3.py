"""diag3: (1) verify in_proj weights == ckpt Wqkv; (2) extreme synthetic cell test; (3) per-layer cosine."""
import sys, types, json
_st = types.ModuleType("torchtext"); _sv = types.ModuleType("torchtext.vocab")
class _V:
    def __init__(self, *a, **k): pass
_sv.Vocab = _V; _st.vocab = _sv
sys.modules["torchtext"] = _st; sys.modules["torchtext.vocab"] = _sv

import numpy as np, torch, scipy.sparse as sp
OUT = "/home/ubuntu/bior/work/"; CKPT = "/home/ubuntu/bior/scgpt_ckpt/"
import scgpt
from scgpt.model import TransformerModel
from scgpt.utils import load_pretrained
dev = torch.device("cuda")

vocab = json.load(open(CKPT + "vocab.json"))
cfg = json.load(open(CKPT + "args.json"))
pad_id = vocab["<pad>"]; cls_id = vocab["<cls>"]
model = TransformerModel(ntoken=len(vocab), d_model=cfg["embsize"], nhead=cfg["nheads"],
    d_hid=cfg["d_hid"], nlayers=cfg["nlayers"], nlayers_cls=cfg["n_layers_cls"], n_cls=1,
    vocab=vocab, dropout=cfg["dropout"], pad_token=cfg["pad_token"], pad_value=cfg["pad_value"],
    do_mvc=True, use_fast_transformer=False, pre_norm=False)
sd = torch.load(CKPT + "best_model.pt", map_location="cpu")
load_pretrained(model, sd, verbose=False)
model.to(dev).eval()

# (1) weight verification
w_ckpt = sd["transformer_encoder.layers.0.self_attn.Wqkv.weight"]
w_mod = model.transformer_encoder.layers[0].self_attn.in_proj_weight.data
print("(1) in_proj max abs diff:", (w_ckpt.to(w_mod.device) - w_mod).abs().max().item())
e_ckpt = sd["encoder.embedding.weight"]; e_mod = model.encoder.embedding.weight.data
print("(1) gene emb max abs diff:", (e_ckpt.to(e_mod.device) - e_mod).abs().max().item())
print("(1) gene emb std:", e_mod.std().item(), "value_encoder lin1 std:", model.value_encoder.linear1.weight.data.std().item())

# (3) per-layer cosine on real cells
d = np.load(OUT + "norman_gate1.npz", allow_pickle=True)
our_syms = d["gene_symbols"].astype(str).tolist()
X = sp.load_npz(OUT + "norman_norm.npz")
gene_ids = np.array([vocab.get(g, -1) for g in our_syms], dtype=np.int64)
keep = gene_ids >= 0
Xv = X[:, keep]; gidv = gene_ids[keep]
d0 = np.load(OUT + "stepB_scf_embeddings.npz", allow_pickle=True)
sel = d0["idx"][:256]
Xcsc = sp.csr_matrix(Xv)

def make_inputs(idxs):
    srcs, exprs = [], []
    for i in idxs:
        r = Xcsc[int(i)]
        nz = r.nonzero()[0]
        g = np.insert(gidv[nz][:1199], 0, cls_id)  # first 1199, deterministic
        v = np.insert(r.data[nz][:1199].astype(np.float32), 0, np.float32(cfg["pad_value"]))
        srcs.append(torch.from_numpy(g).long()); exprs.append(torch.from_numpy(v).float())
    return torch.stack(srcs).to(dev), torch.stack(exprs).to(dev)

# hook per-layer outputs
acts = {}
handles = []
def _mkhook(li):
    def h(m, i, o):
        t = o[0] if isinstance(o, tuple) else o
        if hasattr(t, 'unbound'): t = t.unbound()
        acts[li] = t
    return h

for li, L in enumerate(model.transformer_encoder.layers):
    handles.append(L.register_forward_hook(_mkhook(li)))

def encode_layerwise(src, expr):
    mask = src.eq(pad_id)
    with torch.no_grad():
        out = model._encode(src, expr, src_key_padding_mask=mask)
    return out

src, expr = make_inputs(sel)
out = encode_layerwise(src, expr)
def cosm(E0):
    if hasattr(E0, 'unbound'): E0 = E0.unbound()
    E = E0[:, 0, :] if E0.ndim == 3 else E0
    A = E / E.norm(dim=1, keepdim=True)
    C = (A @ A.T)
    iu = torch.triu_indices(C.shape[0], C.shape[0], 1)
    return C[iu[0], iu[1]].mean().item()
print("(3) final out cos:", round(cosm(out), 5))
for li in sorted(acts):
    if li in (0, 1, 3, 5, 8, 11):
        print(f"(3) after layer {li}: cos {round(cosm(acts[li]), 5)}")
for h in handles: h.remove()

# input-side cosine: gene token embeddings of these cells
with torch.no_grad():
    gemb = model.encoder(src)
print("(3) gene-emb-layer cos:", round(cosm(gemb), 5))

# (2) extreme synthetic cells: cell A expresses housekeeping-ish genes, cell B immunoglobulins
hk = ["CD3E", "MS4A1", "LYZ", "ACTB", "GAPDH", "B2M", "PTPRC", "MALAT1"]
ig = ["IGHG1", "IGHG3", "IGHM", "IGHD", "IGKC", "IGHA1", "IGHA2", "IGLC2"]
def synth(names):
    g, v = [cls_id], [float(cfg["pad_value"])]
    for nme in names:
        if nme in vocab:
            g.append(vocab[nme]); v.append(20.0)
    return torch.tensor([g], dtype=torch.long).to(dev), torch.tensor([v], dtype=torch.float32).to(dev)
sA, vA = synth(hk); sB, vB = synth(ig)
mA = sA.eq(pad_id); mB = sB.eq(pad_id)
with torch.no_grad():
    eA = model._encode(sA, vA, src_key_padding_mask=mA)[:, 0, :]
    eB = model._encode(sB, vB, src_key_padding_mask=mB)[:, 0, :]
c = torch.nn.functional.cosine_similarity(eA, eB).item()
print("(2) extreme synthetic A vs B cos:", round(c, 5), "normA", eA.norm().item(), "normB", eB.norm().item())
# also same genes twice should be identical
with torch.no_grad():
    eA2 = model._encode(sA, vA, src_key_padding_mask=mA)[:, 0, :]
print("(2) A vs A2 max abs diff:", (eA - eA2).abs().max().item())

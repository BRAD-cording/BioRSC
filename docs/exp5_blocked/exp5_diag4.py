"""diag4: is the checkpoint trained? Embedding table stats, synthetic extremes, random-model control."""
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

def build():
    return TransformerModel(ntoken=len(vocab), d_model=cfg["embsize"], nhead=cfg["nheads"],
        d_hid=cfg["d_hid"], nlayers=cfg["nlayers"], nlayers_cls=cfg["n_layers_cls"], n_cls=1,
        vocab=vocab, dropout=cfg["dropout"], pad_token=cfg["pad_token"], pad_value=cfg["pad_value"],
        do_mvc=True, use_fast_transformer=False, pre_norm=False)

model = build()
sd = torch.load(CKPT + "best_model.pt", map_location="cpu")
load_pretrained(model, sd, verbose=False)
model.to(dev).eval()

# (a) embedding table stats: trained tables have heterogeneous row norms; uniform(-0.1,0.1) init -> CV small
Ew = model.encoder.embedding.weight.data
rn = Ew.norm(dim=1)
print(f"(a) emb row norms: mean {rn.mean():.4f} std {rn.std():.4f} cv {rn.std()/rn.mean():.4f} (uniform(-0.1,0.1) init expects cv~{1/np.sqrt(3*512)/ (0.1/np.sqrt(3)):.4f}... see note)")
print(f"(a) emb std {Ew.std():.4f}; init uniform(-0.1,0.1) std = 0.0577")
# transformer weight stats for comparison
w0 = model.transformer_encoder.layers[0].self_attn.in_proj_weight.data
print(f"(a) layer0 in_proj std {w0.std():.4f} (xavier-ish init for (1536,512): ~{np.sqrt(2/(1536+512)):.4f})")

# (b) ckpt identity vs gh_repo bin
sd2 = torch.load("/home/ubuntu/bior/scgpt_ckpt/scgpt_gh_repo_original_model.bin", map_location="cpu")
k = "encoder.embedding.weight"
d = (sd[k].float() - sd2[k].float()).abs().max().item()
k2 = "transformer_encoder.layers.0.self_attn.Wqkv.weight"
d2 = (sd[k2].float() - sd2[k2].float()).abs().max().item()
print(f"(b) best_model.pt vs gh_repo bin: emb maxdiff {d:.6f}, Wqkv maxdiff {d2:.6f}")

# (c) synthetic extreme test
hk = ["CD3E", "MS4A1", "LYZ", "ACTB", "GAPDH", "B2M", "PTPRC", "MALAT1"]
ig = ["IGHG1", "IGHG3", "IGHM", "IGHD", "IGKC", "IGHA1", "IGHA2", "IGLC2"]
def synth(names):
    g = [cls_id]; v = [float(cfg["pad_value"])]
    for nm in names:
        if nm in vocab:
            g.append(vocab[nm]); v.append(20.0)
    return torch.tensor([g], dtype=torch.long).to(dev), torch.tensor([v], dtype=torch.float32).to(dev)
def encode1(m, s, v):
    mask = s.eq(pad_id)
    with torch.no_grad():
        return m._encode(s, v, src_key_padding_mask=mask)[:, 0, :]
sA, vA = synth(hk); sB, vB = synth(ig)
eA = encode1(model, sA, vA); eB = encode1(model, sB, vB)
cAB = torch.nn.functional.cosine_similarity(eA, eB).item()
print(f"(c) ckpt synthetic A-vs-B cos {cAB:.5f}; normA {eA.norm():.2f} normB {eB.norm():.2f}")

# (d) random-init control: same synthetic + real cells
torch.manual_seed(123)
rmodel = build()  # fresh random init
rmodel.to(dev).eval()
# note: build() calls init_weights (emb uniform) but transformer xavier etc random
eA2 = encode1(rmodel, sA, vA); eB2 = encode1(rmodel, sB, vB)
cAB2 = torch.nn.functional.cosine_similarity(eA2, eB2).item()
print(f"(d) random-model synthetic A-vs-B cos {cAB2:.5f}")

# real cells: deterministic first-1199 vocab-matched genes, raw values
d1 = np.load(OUT + "norman_gate1.npz", allow_pickle=True)
our_syms = d1["gene_symbols"].astype(str).tolist()
X = sp.load_npz(OUT + "norman_norm.npz")
gid = np.array([vocab.get(g, -1) for g in our_syms], dtype=np.int64)
keep = gid >= 0
Xv = sp.csr_matrix(X[:, keep]); gidv = gid[keep]
d0 = np.load(OUT + "stepB_scf_embeddings.npz", allow_pickle=True)
sel = d0["idx"][:512]
def make_inputs():
    S, V = [], []
    for i in sel:
        r = Xv[int(i)]
        nz = r.nonzero()[0][:1199]
        g = np.insert(gidv[nz], 0, cls_id)
        v = np.insert(r.data[nz].astype(np.float32), 0, np.float32(cfg["pad_value"]))
        S.append(torch.from_numpy(g).long()); V.append(torch.from_numpy(v).float())
    return torch.stack(S).to(dev), torch.stack(V).to(dev)
S, V = make_inputs()
def cosreal(m):
    mask = S.eq(pad_id)
    with torch.no_grad():
        out = m._encode(S, V, src_key_padding_mask=mask)[:, 0, :].float()
    A = out / out.norm(dim=1, keepdim=True)
    C = A @ A.T
    iu = torch.triu_indices(C.shape[0], C.shape[0], 1)
    return C[iu[0], iu[1]].mean().item()
print(f"(d) real-cell cos: ckpt {cosreal(model):.5f}  random {cosreal(rmodel):.5f}")

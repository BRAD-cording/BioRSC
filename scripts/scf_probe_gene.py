import sys, numpy as np, pandas as pd, torch, pickle, json
from sklearn.linear_model import Ridge

sys.path.insert(0, "/home/ubuntu/BioRSC/backbone/scFoundation/model")
from load import load_model_frommmf

OUT = "/home/ubuntu/bior/work/"
SFDIR = "/home/ubuntu/BioRSC/backbone/scFoundation/"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

gene_list_df = pd.read_csv(SFDIR + "OS_scRNA_gene_index.19264.tsv", header=0, delimiter="\t")
print(gene_list_df.columns.tolist(), len(gene_list_df))
sf_genes = gene_list_df.iloc[:, 0].astype(str).tolist()
print("sf genes", len(sf_genes), sf_genes[:5])

d = np.load(OUT + "norman_gate1.npz", allow_pickle=True)
delta = d["delta"].astype(np.float32)
pert = [str(x) for x in d["pert_genes"]]
gene_syms = d["gene_symbols"].astype(str)
print("ours", len(gene_syms), gene_syms[:5])

# map our gene symbols -> scFoundation index
sf_index = {g: i for i, g in enumerate(sf_genes)}
our2sf = np.array([sf_index.get(g, -1) for g in gene_syms])
hit = (our2sf >= 0).sum()
print("our genes mapped", hit, "/", len(gene_syms))

# map our genes -> row in delta
our_sym2row = {}
for i, g in enumerate(gene_syms):
    our_sym2row.setdefault(g, i)

# perturbation genes -> sf index
pert_idx = []
keep = []
for i, g in enumerate(pert):
    j = sf_index.get(g)
    if j is not None:
        keep.append(i); pert_idx.append(j)
print("pert mapped", len(keep), "/", len(pert), flush=True)

keep = np.array(keep); pert_idx = np.array(pert_idx)
Y = delta[keep]

# load model (gene key for gene embedding = pos_emb + token_emb)
model, config = load_model_frommmf("/home/ubuntu/bior/scfoundation_hf/models.ckpt", key="gene")
model.eval()
print("model loaded", flush=True)

# gene identity embedding: use pos_emb for the sf index (19266 max)
pos_emb = model.pos_emb.weight.detach().cpu().numpy() if hasattr(model.pos_emb, "weight") else None
print("pos_emb shape", None if pos_emb is None else pos_emb.shape)
X = pos_emb[pert_idx]
print("X", X.shape, flush=True)

folds = np.array_split(np.random.RandomState(0).permutation(len(keep)), 5)

def pcc_rows(A, B):
    A = A - A.mean(1, keepdims=True); B = B - B.mean(1, keepdims=True)
    return (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12)

def evalm(P, T):
    pc = pcc_rows(P, T)
    ov = [len(set(np.argsort(-np.abs(P[i]))[:50]) & set(np.argsort(-np.abs(T[i]))[:50])) / 50 for i in range(len(P))]
    mse = float(((P - T) ** 2).mean()); mse0 = float((T ** 2).mean())
    disc = [int(np.argmax(pcc_rows(P[i:i+1], T)[0]) == i) for i in range(len(P))]
    return dict(pcc=float(pc.mean()), overlap50=float(np.mean(ov)), mse=mse, mse_zero=mse0, disc_top1=float(np.mean(disc)))

for a in [1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]:
    allP, allT = [], []
    for f in folds:
        tr = np.setdiff1d(np.arange(len(keep)), f)
        xm = X[tr].mean(0, keepdims=True); xs = X[tr].std(0, keepdims=True) + 1e-6
        rg = Ridge(alpha=a).fit((X[tr]-xm)/xs, Y[tr])
        allP.append(rg.predict((X[f]-xm)/xs)); allT.append(Y[f])
    P = np.concatenate(allP); T = np.concatenate(allT)
    r = evalm(P, T)
    print("alpha", a, json.dumps({k: round(v, 5) for k, v in r.items()}), flush=True)

"""diag6: do scGPT embeddings encode ANY input signal? covariate correlations + label signal."""
import numpy as np, scipy.sparse as sp, json
OUT = "/home/ubuntu/bior/work/"; CKPT = "/home/ubuntu/bior/scgpt_ckpt/"
E = np.load(OUT + "exp5_emb_base.npy")
d0 = np.load(OUT + "stepB_scf_embeddings.npz", allow_pickle=True)
sel = d0["idx"]; labs = d0["labels"].astype(str); typs = d0["types"].astype(str)
d = np.load(OUT + "norman_gate1.npz", allow_pickle=True)
syms = d["gene_symbols"].astype(str).tolist()
vocab = json.load(open(CKPT + "vocab.json"))
gid = np.array([vocab.get(g, -1) for g in syms])
keep = gid >= 0
X = sp.load_npz(OUT + "norman_norm.npz")[:, keep]
Xc = X[sel.astype(int)]
ndet = np.asarray((Xc != 0).sum(1)).ravel().astype(float)
tots = np.asarray(Xc.sum(1)).ravel().astype(float)

En = E / np.linalg.norm(E, axis=1, keepdims=True)
Zc = (En - En.mean(0)) / (En.std(0) + 1e-9)
zc = (ndet - ndet.mean()) / ndet.std(); zt = (tots - tots.mean()) / tots.std()
r_det = (Zc * zc[:, None]).mean(0)
r_tot = (Zc * zt[:, None]).mean(0)
print("max |corr| with detected-gene count:", np.abs(r_det).max(), "argmax dim", np.abs(r_det).argmax())
print("max |corr| with total counts:", np.abs(r_tot).max())

# label signal: ANOVA-style — between-class variance fraction on top dims
lp = labs[typs == "pert"]; Ep = En[typs == "pert"]
cls = np.unique(lp)
mu = Ep.mean(0)
between = np.zeros(Ep.shape[1])
for c in cls:
    m = lp == c
    between += m.sum() * (Ep[m].mean(0) - mu) ** 2
between /= len(lp)
within = ((Ep - mu) ** 2).mean(0)
eta = between / (between + within + 1e-12)
print("eta2 (pert-class variance fraction): mean", eta.mean(), "max", eta.max(), "top5 dims", np.argsort(-eta)[:5])
# compare: same on raw expression PCA? (sanity that classes ARE separable in input space)
from sklearn.decomposition import PCA
Zp = PCA(n_components=64, random_state=0).fit_transform(np.asarray(Xc[typs == "pert"].todense()))
lp2 = lp
mu2 = Zp.mean(0); between2 = np.zeros(Zp.shape[1])
for c in cls:
    m = lp2 == c
    between2 += m.sum() * (Zp[m].mean(0) - mu2) ** 2
between2 /= len(lp2); within2 = ((Zp - mu2) ** 2).mean(0)
eta2 = between2 / (between2 + within2 + 1e-12)
print("expression-PCA eta2: mean", eta2.mean(), "max", eta2.max())

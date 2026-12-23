"""Diagnostics for the chance-level base accuracy: embedding statistics + avg-pool alternative."""
import sys, types, json
_st = types.ModuleType("torchtext"); _sv = types.ModuleType("torchtext.vocab")
class _V:
    def __init__(self, *a, **k): pass
_sv.Vocab = _V; _st.vocab = _sv
sys.modules["torchtext"] = _st; sys.modules["torchtext.vocab"] = _sv

import numpy as np, torch, scipy.sparse as sp
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

OUT = "/home/ubuntu/bior/work/"; CKPT = "/home/ubuntu/bior/scgpt_ckpt/"
E = np.load(OUT + "exp5_emb_base.npy")
print("emb shape", E.shape, "dtype", E.dtype)
n = np.linalg.norm(E, axis=1)
print("norm min/mean/max", n.min(), n.mean(), n.max())
# pairwise cosine (subsample 1000)
rng = np.random.RandomState(0); s = rng.choice(len(E), 1000, replace=False)
En = E[s] / (np.linalg.norm(E[s], axis=1, keepdims=True) + 1e-12)
Cs = En @ En.T
iu = np.triu_indices(1000, 1)
print("pairwise cosine mean/std/min/max:", Cs[iu].mean(), Cs[iu].std(), Cs[iu].min(), Cs[iu].max())
Z = StandardScaler().fit_transform(E)
print("after scaler: col std mean", Z.std(0).mean(), "max", Z.std(0).max(), "n zero-ish cols", int((Z.std(0) < 1e-8).sum()))
P = PCA(n_components=256, random_state=0).fit_transform(Z)
ev = PCA(n_components=10, random_state=0).fit(StandardScaler().fit_transform(E)).explained_variance_ratio_
print("top-10 explained var ratio:", np.round(ev, 4), "sum256 vs total:", P.var(0).sum() / Z.var(0).sum())
print("PCA256 var explained:", PCA(n_components=256, random_state=0).fit(StandardScaler().fit_transform(E)).explained_variance_ratio_.sum())

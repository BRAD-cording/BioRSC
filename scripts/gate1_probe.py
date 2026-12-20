import pickle, numpy as np, pandas as pd, torch, json, sys
from sklearn.linear_model import Ridge
from scipy.stats import pearsonr, wilcoxon

OUT = "/home/ubuntu/bior/work/"
GF = "/home/ubuntu/bior/geneformer_hf/"

d = np.load(OUT + "norman_gate1.npz", allow_pickle=True)
delta = d["delta"].astype(np.float32)
pert = list(d["pert_genes"])
sym = d["gene_symbols"].astype(str)
ensg = d["gene_ids"].astype(str)
counts = d["pert_counts"]
print("delta shape", delta.shape, "n_pert", len(pert))

tok = pickle.load(open(GF + "geneformer/token_dictionary_gc104M.pkl", "rb"))
sym2ens = pickle.load(open(GF + "geneformer/gene_name_id_dict_gc104M.pkl", "rb"))
print("tok", len(tok), "sym2ens", len(sym2ens))

from transformers import AutoModelForMaskedLM
model = AutoModelForMaskedLM.from_pretrained(GF + "Geneformer-V2-104M", local_files_only=True)
W = model.bert.embeddings.word_embeddings.weight.detach().cpu().numpy()
print("W", W.shape)

tok_ids = []
miss = []
for g in pert:
    e = sym2ens.get(g)
    t = tok.get(e) if e else None
    if t is None:
        miss.append(g); tok_ids.append(None)
    else:
        tok_ids.append(int(t))
print("mapped", len(pert) - len(miss), "/", len(pert), "missing:", miss[:20])

keep = [i for i, t in enumerate(tok_ids) if t is not None]
X = np.stack([W[tok_ids[i]] for i in keep])
Y = delta[keep]
pert2 = [pert[i] for i in keep]
print("X", X.shape, "Y", Y.shape)

rng = np.random.RandomState(0)
order = rng.permutation(len(pert2))
K = 5
folds = np.array_split(order, K)

def pcc_rows(A, B):
    A = A - A.mean(1, keepdims=True); B = B - B.mean(1, keepdims=True)
    return (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12)

def topk_overlap(pred, true, k=50):
    tp = np.argsort(-np.abs(pred))[:k]; tt = np.argsort(-np.abs(true))[:k]
    return len(set(tp) & set(tt)) / k

alphas = [1.0, 10.0, 100.0, 1000.0, 10000.0]
res = {a: {"pcc": [], "ov": [], "mse": [], "sig": []} for a in alphas}
base = {"mean_pcc": [], "mean_ov": [], "mean_mse": [], "zero_mse": []}

for f in folds:
    tr = np.setdiff1d(np.arange(len(pert2)), f)
    Xtr, Ytr = X[tr], Y[tr]
    Xte, Yte = X[f], Y[f]
    xm = Xtr.mean(0, keepdims=True); xs = Xtr.std(0, keepdims=True) + 1e-6
    Xtr_s = (Xtr - xm) / xs; Xte_s = (Xte - xm) / xs
    Ymean = Ytr.mean(0)
    for a in alphas:
        rg = Ridge(alpha=a, fit_intercept=True)
        rg.fit(Xtr_s, Ytr)
        P = rg.predict(Xte_s)
        res[a]["pcc"] += list(pcc_rows(P, Yte))
        res[a]["ov"] += [topk_overlap(P[i], Yte[i]) for i in range(len(f))]
        res[a]["mse"].append(float(((P - Yte) ** 2).mean()))
        res[a]["sig"] += [float((np.sign(P[i][np.abs(Yte[i]) > np.percentile(np.abs(Yte[i]), 99)]) ==
                                 np.sign(Yte[i][np.abs(Yte[i]) > np.percentile(np.abs(Yte[i]), 99)])).mean()) for i in range(len(f))]
    B = np.tile(Ymean, (len(f), 1))
    base["mean_pcc"] += list(pcc_rows(B, Yte))
    base["mean_ov"] += [topk_overlap(B[i], Yte[i]) for i in range(len(f))]
    base["mean_mse"].append(float(((B - Yte) ** 2).mean()))
    base["zero_mse"].append(float((Yte ** 2).mean()))

out = {"n_pert": len(pert2), "n_genes": int(Y.shape[1]), "folds": K,
       "baselines": {k: float(np.mean(v)) for k, v in base.items()}}
for a in alphas:
    out[f"alpha_{a}"] = {
        "pcc": float(np.mean(res[a]["pcc"])),
        "overlap@50": float(np.mean(res[a]["ov"])),
        "mse": float(np.mean(res[a]["mse"])),
        "sign_acc_top1pct": float(np.mean(res[a]["sig"])),
    }
out["n_missing_genes"] = len(miss)
out["missing_genes"] = miss[:50]
print(json.dumps(out, indent=2))

# permutation test on best alpha by pcc
best_a = max(alphas, key=lambda a: out[f"alpha_{a}"]["pcc"])
Xo, Yo = X, Y
obs = out[f"alpha_{best_a}"]["pcc"]
null = []
for s in range(200):
    Yp = Yo[np.random.RandomState(1000 + s).permutation(len(Yo))]
    ps = []
    for f in folds:
        tr = np.setdiff1d(np.arange(len(pert2)), f)
        rg = Ridge(alpha=best_a).fit(Xo[tr], Yp[tr])
        P = rg.predict(Xo[f])
        ps += list(pcc_rows(P, Yp[f]))
    null.append(np.mean(ps))
null = np.array(null)
out["perm_test"] = {"best_alpha": best_a, "obs_pcc": obs, "null_mean": float(null.mean()),
                    "null_sd": float(null.std()), "p": float((null >= obs).mean())}
print(json.dumps(out["perm_test"], indent=2))
json.dump(out, open(OUT + "gate1_result.json", "w"), indent=2)
print("saved gate1_result.json")

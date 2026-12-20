import pickle, numpy as np
from sklearn.linear_model import Ridge

OUT = "/home/ubuntu/bior/work/"
GF = "/home/ubuntu/bior/geneformer_hf/"
d = np.load(OUT + "norman_gate1.npz", allow_pickle=True)
delta = d["delta"].astype(np.float32)
ctrl = d["ctrl_mean"].astype(np.float32)
pert = [str(x) for x in d["pert_genes"]]

tok = pickle.load(open(GF + "geneformer/token_dictionary_gc104M.pkl", "rb"))
sym2ens = pickle.load(open(GF + "geneformer/gene_name_id_dict_gc104M.pkl", "rb"))
from transformers import AutoModelForMaskedLM
m = AutoModelForMaskedLM.from_pretrained(GF + "Geneformer-V2-104M", local_files_only=True)
W = m.bert.embeddings.word_embeddings.weight.detach().cpu().numpy()

ids, keep = [], []
for i, g in enumerate(pert):
    e = sym2ens.get(g); t = tok.get(e) if e else None
    if t is not None:
        keep.append(i); ids.append(int(t))
keep = np.array(keep)
X = np.stack([W[t] for t in ids]); Y = delta[keep]; pert2 = [pert[i] for i in keep]
true_expr = ctrl[None, :] + Y
print("n", len(keep), flush=True)

folds = np.array_split(np.random.RandomState(0).permutation(len(pert2)), 5)

def pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def topk_metrics(pred_expr, true_expr_row, k=20):
    idx = np.argsort(-np.abs(true_expr_row - ctrl))[:k]
    a = pred_expr[idx]; b = true_expr_row[idx]
    return float(((a - b) ** 2).mean()), pearson(a, b)

res = {k: {"mse20": [], "pcc20": [], "mse_all": [], "pcc_all": []} for k in ["no_change", "train_mean", "ridge"]}

P_all = np.zeros_like(Y)
for f in folds:
    tr = np.setdiff1d(np.arange(len(pert2)), f)
    xm = X[tr].mean(0, keepdims=True); xs = X[tr].std(0, keepdims=True) + 1e-6
    rg = Ridge(alpha=1e4).fit((X[tr] - xm) / xs, Y[tr])
    P_all[f] = rg.predict((X[f] - xm) / xs)

for i in range(len(pert2)):
    t = true_expr[i]
    preds = {"no_change": ctrl, "train_mean": ctrl + Y.mean(0), "ridge": ctrl + P_all[i]}
    for k, pe in preds.items():
        m20, p20 = topk_metrics(pe, t, 20)
        res[k]["mse20"].append(m20); res[k]["pcc20"].append(p20)
        res[k]["mse_all"].append(float(((pe - t) ** 2).mean())); res[k]["pcc_all"].append(pearson(pe, t))

for k in res:
    print(k, {kk: round(float(np.nanmean(vv)), 5) for kk, vv in res[k].items()}, flush=True)

# significance: paired wilcoxon ridge vs no_change on mse20
from scipy.stats import wilcoxon
for k in ["train_mean"]:
    w = wilcoxon(res["ridge"]["mse20"], res[k]["mse20"])
    print("ridge vs", k, "mse20 wilcoxon p=", float(w.pvalue), flush=True)

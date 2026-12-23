import numpy as np, json
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

OUT = "/home/ubuntu/bior/work/"
d0 = np.load(OUT + "stepB_scf_embeddings.npz", allow_pickle=True)
print("npz keys:", list(d0.keys()))
sel = d0["idx"]; labs = d0["labels"].astype(str); typs = d0["types"].astype(str)
Zp_all = labs[typs == "pert"]; lp = Zp_all

def score_logistic(Cemb):
    Z = StandardScaler().fit_transform(Cemb)
    Z = PCA(n_components=256, random_state=0).fit_transform(Z)
    Zp = Z[typs == "pert"]
    skf = StratifiedKFold(5, shuffle=True, random_state=123)
    per = np.zeros(len(lp), dtype=bool)
    for tr, te in skf.split(Zp, lp):
        clf = make_pipeline(LogisticRegression(max_iter=2000, C=1.0))
        clf.fit(Zp[tr], lp[tr])
        per[te] = (clf.predict(Zp[te]) == lp[te])
    return float(per.mean())

res = {}
if "emb" in d0:
    res["base_logistic"] = score_logistic(d0["emb"])
    print("base", res["base_logistic"], flush=True)
else:
    print("NO EMB IN NPZ — base logistic skipped", flush=True)

for name in ["rand_head_50", "rand_head_70", "rand_head_90", "rand_ffn_90", "mag_ffn_70"]:
    C = np.load(OUT + f"compress_{name}.npy")
    res[f"{name}_logistic"] = score_logistic(C)
    print(name, res[f"{name}_logistic"], flush=True)

json.dump(res, open(OUT + "exp1d_logistic_probe.json", "w"), indent=2)
print("DONE")

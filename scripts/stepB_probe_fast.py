import numpy as np, json
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression

d = np.load("/home/ubuntu/bior/work/stepB_scf_embeddings.npz", allow_pickle=True)
C = d["C"].astype(np.float32); lab = d["labels"].astype(str); typ = d["types"].astype(str)
print("C", C.shape, "labels", len(set(lab)), flush=True)

# PCA (unsupervised)
Z = StandardScaler().fit_transform(C)
Z = PCA(n_components=256, random_state=0).fit_transform(Z).astype(np.float32)
Zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)

pert = typ == "pert"
Zp, lp = Zn[pert], lab[pert]
classes = sorted(set(lp))
print("pert", Zp.shape, "classes", len(classes), flush=True)

skf = StratifiedKFold(5, shuffle=True, random_state=0)

def centroid_cv(X, y):
    accs = []
    for tr, te in skf.split(X, y):
        cs = {}
        for c in np.unique(y[tr]):
            m = X[tr][y[tr] == c].mean(0)
            cs[c] = m / (np.linalg.norm(m) + 1e-12)
        M = np.stack([cs[c] for c in sorted(cs)])
        cls = sorted(cs)
        sim = X[te] @ M.T
        pred = np.array(cls)[sim.argmax(1)]
        accs.append((pred == y[te]).mean())
    return float(np.mean(accs)), accs

acc, folds = centroid_cv(Zp, lp)
print("centroid CV acc", round(acc, 4), "chance", round(1/len(classes), 4), flush=True)

def knn1_cv(X, y):
    accs = []
    for tr, te in skf.split(X, y):
        sim = X[te] @ X[tr].T
        pred = y[tr][sim.argmax(1)]
        accs.append((pred == y[te]).mean())
    return float(np.mean(accs))

acc_knn = knn1_cv(Zp, lp)
print("1NN cosine acc", round(acc_knn, 4), flush=True)

rng = np.random.RandomState(42)
lp_shuf = lp.copy(); rng.shuffle(lp_shuf)
acc_shuf, _ = centroid_cv(Zp, lp_shuf)
print("permuted centroid acc", round(acc_shuf, 4), flush=True)

# binary ctrl vs pert (fast logistic on 256 dims)
ybin = (typ == "pert").astype(int)
accs = []
for tr, te in skf.split(Z, ybin):
    clf = LogisticRegression(max_iter=500, C=1.0).fit(Z[tr], ybin[tr])
    accs.append((clf.predict(Z[te]) == ybin[te]).mean())
print("ctrl-vs-pert binary acc", float(np.mean(accs)), flush=True)

res = {"pert_centroid_acc": acc, "chance": 1/len(classes), "pert_1nn_acc": acc_knn,
       "permuted_centroid_acc": acc_shuf, "ctrl_vs_pert_acc": float(np.mean(accs))}
json.dump(res, open("/home/ubuntu/bior/work/stepB_result.json", "w"), indent=2)
print(json.dumps(res, indent=2))

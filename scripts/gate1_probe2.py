import pickle, numpy as np, json
from sklearn.linear_model import Ridge

OUT = "/home/ubuntu/bior/work/"
GF = "/home/ubuntu/bior/geneformer_hf/"

d = np.load(OUT + "norman_gate1.npz", allow_pickle=True)
delta = d["delta"].astype(np.float32)
pert = [str(x) for x in d["pert_genes"]]

tok = pickle.load(open(GF + "geneformer/token_dictionary_gc104M.pkl", "rb"))
sym2ens = pickle.load(open(GF + "geneformer/gene_name_id_dict_gc104M.pkl", "rb"))
from transformers import AutoModelForMaskedLM
model = AutoModelForMaskedLM.from_pretrained(GF + "Geneformer-V2-104M", local_files_only=True)
W = model.bert.embeddings.word_embeddings.weight.detach().cpu().numpy()

ids, keep, miss = [], [], []
for i, g in enumerate(pert):
    e = sym2ens.get(g); t = tok.get(e) if e else None
    if t is None: miss.append(g)
    else: keep.append(i); ids.append(int(t))
X = np.stack([W[t] for t in ids]); Y = delta[keep]; pert2 = [pert[i] for i in keep]
print("X", X.shape, "Y", Y.shape, "missing", len(miss), flush=True)

# perturbation-specific component: remove cross-perturbation mean response
Yc = Y - Y.mean(0, keepdims=True)
print("Yc variance fraction:", float(Yc.var() / Y.var()), flush=True)

rng = np.random.RandomState(0)
folds = np.array_split(rng.permutation(len(pert2)), 5)

def pcc_rows(A, B):
    A = A - A.mean(1, keepdims=True); B = B - B.mean(1, keepdims=True)
    return (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12)

def overlap(pred, true, k=50):
    return len(set(np.argsort(-np.abs(pred))[:k]) & set(np.argsort(-np.abs(true))[:k])) / k

def run(Yt, alpha=1000.0):
    pccs, ovs, sigs, disc, mse, mse0 = [], [], [], [], [], []
    for f in folds:
        tr = np.setdiff1d(np.arange(len(pert2)), f)
        xm = X[tr].mean(0, keepdims=True); xs = X[tr].std(0, keepdims=True) + 1e-6
        rg = Ridge(alpha=alpha).fit((X[tr]-xm)/xs, Yt[tr])
        P = rg.predict((X[f]-xm)/xs)
        T = Yt[f]
        pccs += list(pcc_rows(P, T))
        ovs += [overlap(P[i], T[i]) for i in range(len(f))]
        for i in range(len(f)):
            top = np.abs(T[i]) > np.percentile(np.abs(T[i]), 99)
            sigs.append(float((np.sign(P[i][top]) == np.sign(T[i][top])).mean()))
        # discrimination: 1-NN over test fold true deltas
        for i in range(len(f)):
            c = pcc_rows(P[i:i+1], T)[0]
            disc.append(int(np.argmax(c) == i))
        mse.append(float(((P - T) ** 2).mean()))
        mse0.append(float((T ** 2).mean()))
    return dict(pcc=float(np.mean(pccs)), overlap50=float(np.mean(ovs)),
                sign_top1pct=float(np.mean(sigs)), disc_top1=float(np.mean(disc)),
                mse=float(np.mean(mse)), mse_zero=float(np.mean(mse0)))

res = {"Y_centered": {f"alpha{a}": run(Yc, a) for a in [1.0, 10.0, 100.0, 1000.0, 10000.0]}}
print(json.dumps(res, indent=2), flush=True)

# permutation test on centered Y, alpha best-ish 1000
best = 1000.0
obs = run(Yc, best)["pcc"]
null = []
for s in range(100):
    Yp = Yc[np.random.RandomState(2000 + s).permutation(len(Yc))]
    null.append(run(Yp, best)["pcc"])
null = np.array(null)
res["perm"] = {"obs": obs, "null_mean": float(null.mean()), "null_sd": float(null.std()),
               "p": float((null >= obs).mean())}
print(json.dumps(res["perm"], indent=2))

# uncentered baseline reference: correlation of model preds with raw Y (already ~0.997); skip
json.dump(res, open(OUT + "gate1_result2.json", "w"), indent=2)
print("saved gate1_result2.json")

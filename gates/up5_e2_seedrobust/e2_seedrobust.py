# E2: seed-robust official-pipeline Geneformer anchor (BioRSC R6 / coverage2 E2)
# Extends up5 official anchor (selection seed 123, CV weak=0/strong=123) to
# selection seeds {123, 456, 789} x CV weak {0,1,2} x CV strong {123,456,789}.
# Sanity-gated: fresh base embeds + seed123 re-probe must reproduce up5 artifacts
# (tol 1e-9 exact-path / 0.003 prevrun) BEFORE any surgery runs.
import sys, time, json, pickle
import numpy as np, torch
from datasets import load_from_disk
from transformers import BertForMaskedLM
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

W = "/home/ubuntu/bior/work/"; G = "/home/ubuntu/bior/geneformer_hf/"
dev = "cuda"
OUT = W + "e2_official_seedrobust_verdict.json"
T0 = time.time()
res = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "task": "E2 seed-robust official-pipeline Geneformer anchor (BioRSC R6)",
       "status": "running",
       "design": {"selection_seeds": [123, 456, 789], "cv_weak": [0, 1, 2], "cv_strong": [123, 456, 789],
                  "layers": {"official": 11, "finallayer": -1}, "gpu": "CUDA_VISIBLE_DEVICES=1",
                  "note": "cell subset (3650) fixed from up5_prep RandomState(0); labels from stepB_scf_embeddings.npz; PCA rs=0 fitted on full matrix per original protocol; surgery = zero 90% heads by ascending L2^2 importance, RandomState(seed).choice"}
           }
def save():
    res["elapsed_sec"] = round(time.time() - T0, 1)
    json.dump(res, open(OUT, "w"), indent=1)

d0 = np.load(W + "stepB_scf_embeddings.npz", allow_pickle=True)
labs = d0["labels"].astype(str); typs = d0["types"].astype(str)
pert = typs == "pert"; lp = labs[pert]
print("labels n =", len(lp), "total =", len(labs), flush=True)
ds = load_from_disk(W + "up5_norman_3650_official.dataset")
inp = [list(x) for x in ds["input_ids"]]
td = pickle.load(open(G + "geneformer/token_dictionary_gc104M.pkl", "rb")); PAD = td["<pad>"]

def probe_multi(Zall):
    Z = StandardScaler().fit_transform(Zall)
    Z = PCA(n_components=256, random_state=0).fit_transform(Z)
    Zp = Z[pert]
    zn = Zp / (np.linalg.norm(Zp, axis=1, keepdims=True) + 1e-12)
    outw = {}
    for cv in res["design"]["cv_weak"]:
        skf = StratifiedKFold(5, shuffle=True, random_state=cv); per = np.zeros(len(lp), dtype=bool)
        for tr, te in skf.split(zn, lp):
            cc = sorted(set(lp[tr])); M = np.stack([zn[tr][lp[tr] == c].mean(0) for c in cc])
            M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
            per[te] = (np.array(cc)[(zn[te] @ M.T).argmax(1)] == lp[te])
        outw[str(cv)] = float(per.mean())
    outs = {}
    for cv in res["design"]["cv_strong"]:
        skf = StratifiedKFold(5, shuffle=True, random_state=cv); per2 = np.zeros(len(lp), dtype=bool)
        for tr, te in skf.split(Zp, lp):
            clf = LogisticRegression(C=1.0, max_iter=2000); clf.fit(Zp[tr], lp[tr])
            per2[te] = clf.predict(Zp[te]) == lp[te]
        outs[str(cv)] = float(per2.mean())
    return {"weak_centroid": outw, "strong_logistic": outs}

def embed(model, idxs, layer_idx, bs=8):
    out = []
    for b0 in range(0, len(idxs), bs):
        batch = [inp[i] for i in idxs[b0:b0 + bs]]
        L = max(len(s) for s in batch)
        it = np.full((len(batch), L), PAD, dtype=np.int64); mk = np.zeros((len(batch), L), dtype=np.int64)
        for r, s in enumerate(batch):
            it[r, :len(s)] = s; mk[r, :len(s)] = 1
        with torch.no_grad():
            o = model.bert(input_ids=torch.tensor(it).to(dev), attention_mask=torch.tensor(mk).to(dev))
        h = o.hidden_states[layer_idx]
        out.append(torch.stack([h[r, 1:len(batch[r]) - 1, :].mean(0) for r in range(len(batch))]).float().cpu())
        del o, h
        torch.cuda.empty_cache()
    return torch.cat(out).numpy()

def load_model():
    return BertForMaskedLM.from_pretrained(G + "Geneformer-V2-104M", output_hidden_states=True).to(dev).eval()

def surgery(model, seed):
    genc = model.bert.encoder.layer; cfg = model.config; hd = cfg.hidden_size // cfg.num_attention_heads
    ghs = []
    for li, L in enumerate(genc):
        attn = L.attention.self
        for h in range(cfg.num_attention_heads):
            a, b = h * hd, (h + 1) * hd
            sc = (attn.query.weight[a:b].pow(2).sum() + attn.key.weight[a:b].pow(2).sum()
                  + attn.value.weight[a:b].pow(2).sum() + L.attention.output.dense.weight[:, a:b].pow(2).sum()).item()
            ghs.append((sc, li, h))
    ghs.sort(); gnh = len(ghs)
    rs = np.random.RandomState(seed)
    items = [ghs[i] for i in rs.choice(gnh, int(gnh * 0.90), replace=False)]
    with torch.no_grad():
        for _, li, h in items:
            L = genc[li]; attn = L.attention.self; a, b = h * hd, (h + 1) * hd
            attn.query.weight[a:b] = 0; attn.key.weight[a:b] = 0; attn.value.weight[a:b] = 0
            L.attention.output.dense.weight[:, a:b] = 0
    return {"n_heads_total": gnh, "n_heads_zeroed": len(items), "selection_seed": seed}

allidx = np.arange(len(inp))
TOL_REPRO = 1e-9; TOL_PREVRUN = 0.003

# ---- Phase 0: sanity anchors (no surgery) ----
base_re = np.load(W + "up5_official_base_reordered.npy")
pr_base_npy = probe_multi(base_re)
res["sanity"] = {"base_npy_reprobe": pr_base_npy,
                 "expected_base_npy": {"weak_centroid_cv0": 0.054603174603174605, "strong_logistic_cv123": 0.0838095238095238},
                 "expected_finallayer_prevrun": {"weak_centroid_cv0": 0.06507936507936508, "strong_logistic_cv123": 0.10253968253968254}}
save()
ok1 = abs(pr_base_npy["weak_centroid"]["0"] - 0.054603174603174605) < TOL_REPRO and abs(pr_base_npy["strong_logistic"]["123"] - 0.0838095238095238) < TOL_REPRO
print("ok1 base npy reprobe:", ok1, pr_base_npy, flush=True)
model = load_model()
t1 = time.time(); e_base_off = embed(model, allidx, 11); print("embed base official %.1fs" % (time.time()-t1), flush=True)
maxabs = float(np.abs(e_base_off - base_re).max())
res["sanity"]["base_layer11_fresh_vs_npy_maxabs"] = maxabs
ok2 = maxabs < 1e-4
print("ok2 fresh base vs npy maxabs:", maxabs, flush=True)
t1 = time.time(); e_base_fin = embed(model, allidx, -1); print("embed base finallayer %.1fs" % (time.time()-t1), flush=True)
np.save(W + "e2_official_base_finallayer.npy", e_base_fin)
pr_base_fin = probe_multi(e_base_fin)
res["sanity"]["base_finallayer_fresh_probe"] = pr_base_fin
ok3 = abs(pr_base_fin["weak_centroid"]["0"] - 0.06507936507936508) < TOL_PREVRUN and abs(pr_base_fin["strong_logistic"]["123"] - 0.10253968253968254) < TOL_PREVRUN
print("ok3 finallayer base vs prevrun:", ok3, pr_base_fin, flush=True)
del model; torch.cuda.empty_cache()
pr123_off = probe_multi(np.load(W + "up5_official_rand_head_90.npy"))
pr123_fin = probe_multi(np.load(W + "up5_official_rand_head_90_finallayer.npy"))
res["sanity"]["seed123_ablation_reprobe"] = {"official": pr123_off, "finallayer": pr123_fin,
    "expected_official": {"weak_centroid_cv0": 0.04285714285714286, "strong_logistic_cv123": 0.051111111111111114},
    "expected_finallayer": {"weak_centroid_cv0": 0.04317460317460318, "strong_logistic_cv123": 0.05238095238095238}}
ok4 = abs(pr123_off["weak_centroid"]["0"] - 0.04285714285714286) < TOL_REPRO and abs(pr123_off["strong_logistic"]["123"] - 0.051111111111111114) < TOL_REPRO
ok5 = abs(pr123_fin["weak_centroid"]["0"] - 0.04317460317460318) < TOL_REPRO and abs(pr123_fin["strong_logistic"]["123"] - 0.05238095238095238) < TOL_REPRO
print("ok4/ok5 seed123 reprobe:", ok4, ok5, flush=True)
res["sanity"]["pass"] = bool(ok1 and ok2 and ok3 and ok4 and ok5)
save()
if not res["sanity"]["pass"]:
    res["status"] = "sanity_fail"; save()
    print("SANITY FAIL - aborting before surgery", flush=True); sys.exit(1)
print("SANITY PASS", flush=True)

# ---- Phase 1: new selection seeds (fresh model per seed) ----
res["per_seed"] = {}
res["per_seed"]["123"] = {"official": pr123_off, "finallayer": pr123_fin,
                          "base_official": pr_base_npy, "base_finallayer": pr_base_fin,
                          "surgery": {"selection_seed": 123, "note": "existing up5 artifacts, re-probed"}}
for s in [456, 789]:
    model = load_model()
    sg = surgery(model, s)
    print("seed", s, "surgery:", sg, flush=True)
    t1 = time.time(); e_off = embed(model, allidx, 11); print("embed s%d official %.1fs" % (s, time.time()-t1), flush=True)
    np.save(W + "e2_rh90_s%d_official.npy" % s, e_off)
    t1 = time.time(); e_fin = embed(model, allidx, -1); print("embed s%d finallayer %.1fs" % (s, time.time()-t1), flush=True)
    np.save(W + "e2_rh90_s%d_finallayer.npy" % s, e_fin)
    del model; torch.cuda.empty_cache()
    res["per_seed"][str(s)] = {"surgery": sg, "official": probe_multi(e_off), "finallayer": probe_multi(e_fin),
                               "base_official": pr_base_npy, "base_finallayer": pr_base_fin}
    save()
    print("seed", s, "done", flush=True)

# ---- Phase 2: deltas + summary ----
res["deltas"] = {}
for s in ["123", "456", "789"]:
    ps = res["per_seed"][s]
    res["deltas"][s] = {}
    for layer in ["official", "finallayer"]:
        base = ps["base_official"] if layer == "official" else ps["base_finallayer"]
        res["deltas"][s][layer] = {}
        for metric in ["weak_centroid", "strong_logistic"]:
            res["deltas"][s][layer][metric] = {cv: round(ps[layer][metric][cv] - base[metric][cv], 6)
                                               for cv in ps[layer][metric]}
summary = {}
for layer in ["official", "finallayer"]:
    for metric, cvs in [("weak_centroid", res["design"]["cv_weak"]), ("strong_logistic", res["design"]["cv_strong"])]:
        for cv in cvs:
            key = str(cv)
            vals = [res["deltas"][s][layer][metric][key] for s in ["123", "456", "789"]]
            summary[layer + "|" + metric + "|cv" + key] = {"deltas": vals,
                "all_negative": all(v < 0 for v in vals),
                "mean": round(float(np.mean(vals)), 6), "min": min(vals), "max": max(vals)}
res["summary"] = summary
n_neg = sum(1 for v in summary.values() if v["all_negative"])
res["verdict"] = {"n_combos": len(summary), "n_all_negative": n_neg,
                  "sign_consistency": n_neg == len(summary),
                  "continuity_seed123_official_weak_cv0": res["deltas"]["123"]["official"]["weak_centroid"]["0"],
                  "note": "delta = ablated - base within same layer and cv seed; base finallayer from fresh e2 embed (prevrun continuity checked in sanity)"}
res["provenance"] = {"script": "e2_seedrobust.py", "env": "venv py3.12 torch " + torch.__version__,
                     "input_npy": ["up5_official_base_reordered.npy", "up5_official_rand_head_90.npy", "up5_official_rand_head_90_finallayer.npy"],
                     "new_npy": ["e2_official_base_finallayer.npy", "e2_rh90_s456_official.npy", "e2_rh90_s456_finallayer.npy", "e2_rh90_s789_official.npy", "e2_rh90_s789_finallayer.npy"],
                     "anchor_source": "BioRSC/gates/up5_c4_official_anchor.json + up5_official_eval3.json"}
res["status"] = "completed"; save()
print("WROTE", OUT, flush=True); print("DONE", res["elapsed_sec"], flush=True)
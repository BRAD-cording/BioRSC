import sys, time, json
import numpy as np, torch, pandas as pd
from datasets import load_from_disk
from transformers import BertForMaskedLM
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

W = "/home/ubuntu/bior/work/"; G = "/home/ubuntu/bior/geneformer_hf/"; dev = "cuda"
t0 = time.time()

d0 = np.load(W + "stepB_scf_embeddings.npz", allow_pickle=True)
labs = d0["labels"].astype(str); typs = d0["types"].astype(str)
pert = typs == "pert"; lp = labs[pert]

ds = load_from_disk(W + "up5_norman_3650_official.dataset")
inp = [list(x) for x in ds["input_ids"]]
import pickle
td = pickle.load(open(G + "geneformer/token_dictionary_gc104M.pkl", "rb")); PAD = td["<pad>"]

def probe(Zall):
    Z = StandardScaler().fit_transform(Zall); Z = PCA(n_components=256, random_state=0).fit_transform(Z); Zp = Z[pert]
    zn = Zp / (np.linalg.norm(Zp, axis=1, keepdims=True) + 1e-12)
    skf = StratifiedKFold(5, shuffle=True, random_state=0); per = np.zeros(len(lp), dtype=bool)
    for tr, te in skf.split(zn, lp):
        cc = sorted(set(lp[tr])); M = np.stack([zn[tr][lp[tr] == c].mean(0) for c in cc]); M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
        per[te] = (np.array(cc)[(zn[te] @ M.T).argmax(1)] == lp[te])
    acc_c = float(per.mean())
    skf = StratifiedKFold(5, shuffle=True, random_state=123); per2 = np.zeros(len(lp), dtype=bool)
    for tr, te in skf.split(Zp, lp):
        clf = LogisticRegression(C=1.0, max_iter=2000); clf.fit(Zp[tr], lp[tr]); per2[te] = clf.predict(Zp[te]) == lp[te]
    return {"weak_centroid_cv0": acc_c, "strong_logistic_cv123": float(per2.mean())}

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

model = BertForMaskedLM.from_pretrained(G + "Geneformer-V2-104M", output_hidden_states=True).to(dev).eval()
nlayers = model.config.num_hidden_layers
layer_official = nlayers - 1
print("nlayers", nlayers, "official layer", layer_official, flush=True)

base_re = np.load(W + "up5_official_base_reordered.npy")   # official CSV reordered with pyarrow sort order
res = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "nlayers": int(nlayers), "official_layer": int(layer_official),
       "probe_official_base": probe(base_re)}
print("probe official base (reordered):", res["probe_official_base"], flush=True)

mini = embed(model, np.arange(16), layer_official)
print("mini16 maxabs vs reordered csv:", float(np.abs(mini - base_re[:16]).max()), flush=True)
res["mini16_maxabs_vs_reordered"] = float(np.abs(mini - base_re[:16]).max())

allidx = np.arange(len(inp))
# surgery: rand_head_90 seed 123 (same as exp4_sweep/geneformer_sweep)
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
rs = np.random.RandomState(123)
items = [ghs[i] for i in rs.choice(gnh, int(gnh * 0.90), replace=False)]
with torch.no_grad():
    for _, li, h in items:
        L = genc[li]; attn = L.attention.self; a, b = h * hd, (h + 1) * hd
        attn.query.weight[a:b] = 0; attn.key.weight[a:b] = 0; attn.value.weight[a:b] = 0
        L.attention.output.dense.weight[:, a:b] = 0

t1 = time.time(); e90_off = embed(model, allidx, layer_official)
print("e90 official layer %.1fs" % (time.time() - t1), flush=True)
np.save(W + "up5_official_rand_head_90.npy", e90_off)
res["probe_rand_head_90_official"] = probe(e90_off)
print("probe 90 official layer:", res["probe_rand_head_90_official"], flush=True)

t1 = time.time(); e90_fin = embed(model, allidx, -1)
print("e90 final layer %.1fs" % (time.time() - t1), flush=True)
np.save(W + "up5_official_rand_head_90_finallayer.npy", e90_fin)
res["probe_rand_head_90_finallayer"] = probe(e90_fin)
print("probe 90 final layer:", res["probe_rand_head_90_finallayer"], flush=True)

pb = res["probe_official_base"]; p9 = res["probe_rand_head_90_official"]
res["deltas_official"] = {k: p9[k] - pb[k] for k in pb}
res["probe_base_finallayer_prevrun"] = {"weak_centroid_cv0": 0.06507936507936508, "strong_logistic_cv123": 0.10253968253968254}
pf = res["probe_base_finallayer_prevrun"]; p9f = res["probe_rand_head_90_finallayer"]
res["deltas_finallayer_vs_prevbase"] = {k: p9f[k] - pf[k] for k in pf}
res["published_gf_base_weak"] = 0.0667; res["published_gf_90_delta_mean10_weak"] = -0.024
res["elapsed"] = round(time.time() - t0, 1)
json.dump(res, open(W + "up5_official_eval3.json", "w"), indent=1)
print("WROTE up5_official_eval3.json", flush=True); print("DONE", res["elapsed"], flush=True)

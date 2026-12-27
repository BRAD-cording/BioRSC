import sys, os, time, json, pickle, warnings, datetime
import numpy as np, pandas as pd, torch, scipy.sparse as sp
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
warnings.filterwarnings("ignore")

OUT = "/home/ubuntu/bior/work/"
GATES = "/home/ubuntu/BioRSC/gates/"
GFD = "/home/ubuntu/bior/geneformer_hf/"
SFDIR = "/home/ubuntu/BioRSC/backbone/scFoundation/"
GATEF = GATES + "up3_gse161824_strong.json"

stage = sys.argv[1] if len(sys.argv) > 1 else "gf"
now = lambda: datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

X = sp.load_npz(OUT + "exp4_kras_matrix.npz")
lab_df = pd.read_csv(OUT + "exp4_subset_labels.csv")
labs = lab_df["label"].astype(str).values
genes = pd.read_csv("/home/ubuntu/bior/data/gse161824/GSE161824_A549_KRAS.rawcounts.genes.csv.gz", header=None)[0].astype(str).tolist()
classes = sorted(set(labs.tolist()))
n = len(labs)
chance = 1.0 / len(classes)
exp4 = json.load(open(OUT + "exp4_sweep_result.json"))

if os.path.exists(GATEF):
    state = json.load(open(GATEF))
else:
    state = {
        "task": "up3 GSE161824 (A549 KRAS) strong-probe replication (Panel-R3 BR dim2)",
        "status": "INCOMPLETE",
        "started_utc": now(),
        "meta": {
            "dataset": "GSE161824 A549 KRAS Perturb-seq",
            "n_cells": int(n),
            "n_classes": int(len(classes)),
            "cells_per_class": 30,
            "balanced": True,
            "chance": chance,
            "feature_dim_raw": int(X.shape[1]),
            "label_source": "exp4_subset_labels.csv (exp4_prep.py: >=30 cells/class, 30 sampled per class, rs=7)",
        },
        "protocol": {
            "prep": "StandardScaler -> PCA(256, random_state=0) -> L2 row-normalize (fit on all cells, label-free; as in exp4/exp2)",
            "weak": "cosine nearest-centroid, StratifiedKFold(5, shuffle, random_state=0) (exp4 exact)",
            "strong": "LogisticRegression(C=1.0, max_iter=2000) on PCA-256 L2-normalized features, StratifiedKFold(5, shuffle, random_state=123) (exp1d/fix_strong_seeds convention)",
            "strong_variant": "StandardScaler() + LogisticRegression(C=1.0, max_iter=1000) (exp2 anchor pipeline)",
            "c_sweep": [0.1, 1.0, 10.0],
            "bootstrap_ci": "1000 class-level resamples, seed 0",
        },
        "weak": {"exp4_reference": exp4, "reproduced": {"gf": {}, "scf": {}}, "diff": {"gf": {}, "scf": {}}, "anchor_tolerance": 0.003, "anchor_pass": {}},
        "strong": {"gf": {}, "scf": {}},
        "c_sweep": {"gf": {}, "scf": {}},
        "strong_variant_internal_scaler": {"gf": {}, "scf": {}},
        "not_assessed": [],
        "budget": {"gpu_seconds": 0.0, "probe_seconds": 0.0},
        "notes": [],
    }

state["updated_utc"] = now()

def save_state():
    state["updated_utc"] = now()
    tmp = GATEF + ".tmp"
    json.dump(state, open(tmp, "w"), indent=2)
    os.replace(tmp, GATEF)

save_state()

def prep(C):
    Z = StandardScaler().fit_transform(C)
    Z = PCA(n_components=256, random_state=0).fit_transform(Z).astype(np.float32)
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)

CLS_IDX = [np.where(labs == c)[0] for c in classes]

def boot_ci(per, reps=1000, seed=0):
    accs = np.array([per[i].mean() for i in CLS_IDX])
    rs = np.random.RandomState(seed)
    b = accs[rs.randint(0, len(accs), (reps, len(accs)))].mean(axis=1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

def weak_probe(Z):
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    per = np.zeros(len(Z), dtype=bool); folds = []
    for tr, te in skf.split(Z, labs):
        cc = sorted(set(labs[tr]))
        M = np.stack([Z[tr][labs[tr] == c].mean(0) for c in cc])
        M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
        pred = np.array(cc)[(Z[te] @ M.T).argmax(1)]
        per[te] = (pred == labs[te]); folds.append(float(per[te].mean()))
    return {"acc": float(per.mean()), "ci95": boot_ci(per), "fold_accs": folds}

def strong_probe(Z, Cval=1.0, cv_seed=123, max_iter=2000, internal_scaler=False):
    t0 = time.time()
    skf = StratifiedKFold(5, shuffle=True, random_state=cv_seed)
    per = np.zeros(len(Z), dtype=bool); folds = []; nit = 0
    for tr, te in skf.split(Z, labs):
        if internal_scaler:
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=Cval, max_iter=max_iter))
        else:
            clf = LogisticRegression(C=Cval, max_iter=max_iter)
        clf.fit(Z[tr], labs[tr])
        core = clf[-1] if internal_scaler else clf
        nit = max(nit, int(np.max(core.n_iter_)))
        pred = clf.predict(Z[te])
        per[te] = (pred == labs[te]); folds.append(float(per[te].mean()))
    dt = time.time() - t0
    return {"acc": float(per.mean()), "ci95": boot_ci(per), "fold_accs": folds,
            "C": Cval, "cv_seed": cv_seed, "max_iter": max_iter,
            "internal_scaler": internal_scaler, "max_n_iter_seen": nit, "probe_seconds": round(dt, 1)}

def eval_and_store(model_key, cond, Cemb, is_base):
    Z = prep(Cemb)
    w = weak_probe(Z)
    ref = exp4.get(model_key, {}).get(cond)
    state["weak"]["reproduced"].setdefault(model_key, {})[cond] = w["acc"]
    if ref is not None:
        d = w["acc"] - ref
        state["weak"]["diff"].setdefault(model_key, {})[cond] = d
        state["weak"]["anchor_pass"].setdefault(model_key, {})[cond] = bool(abs(d) <= 0.003)
    state["weak"].setdefault("_fold_accs", {}).setdefault(model_key, {})[cond] = w["fold_accs"]
    save_state()

    t0 = time.time()
    s = strong_probe(Z, Cval=1.0, cv_seed=123, max_iter=2000)
    state["budget"]["probe_seconds"] += time.time() - t0
    state["strong"].setdefault(model_key, {})[cond] = s
    save_state()
    print(f"[{model_key}] {cond} weak={w['acc']:.4f} (ref={ref}) strong={s['acc']:.4f} niter={s['max_n_iter_seen']} dt={s['probe_seconds']}s", flush=True)

    if state["budget"]["probe_seconds"] < 1800:
        sweep = {"1.0": s["acc"]}
        for Cv in (0.1, 10.0):
            t0 = time.time()
            r = strong_probe(Z, Cval=Cv, cv_seed=123, max_iter=2000)
            state["budget"]["probe_seconds"] += time.time() - t0
            sweep[str(Cv)] = r["acc"]
            save_state()
        state["c_sweep"].setdefault(model_key, {})[cond] = sweep
        if is_base:
            t0 = time.time()
            v = strong_probe(Z, Cval=1.0, cv_seed=123, max_iter=1000, internal_scaler=True)
            state["budget"]["probe_seconds"] += time.time() - t0
            state["strong_variant_internal_scaler"].setdefault(model_key, {})[cond] = {
                "acc": v["acc"], "ci95": v["ci95"], "fold_accs": v["fold_accs"], "max_n_iter_seen": v["max_n_iter_seen"]}
        save_state()
    else:
        state["c_sweep"].setdefault(model_key, {}).setdefault(cond, {"1.0": s["acc"], "note": "remaining C values skipped: probe budget guard"})
        save_state()

GPU_GUARD = 2700.0

# ============== Geneformer ==============
if stage == "gf":
    dev = torch.device("cuda")
    td = pickle.load(open(GFD + "geneformer/token_dictionary_gc104M.pkl", "rb"))
    gn = pickle.load(open(GFD + "geneformer/gene_name_id_dict_gc104M.pkl", "rb"))
    gm = pickle.load(open(GFD + "geneformer/gene_median_dictionary_gc104M.pkl", "rb"))
    CLS, EOS, PAD = td["<cls>"], td["<eos>"], td["<pad>"]
    sym2tok = {}; sym2med = {}
    for s_, e_ in gn.items():
        t = td.get(e_)
        if t is not None:
            sym2tok[s_] = t; sym2med[s_] = float(gm.get(e_, 1.0))

    def tok_row(i):
        s_, e_ = X.indptr[i], X.indptr[i + 1]
        cols = X.indices[s_:e_]; vals = np.expm1(X.data[s_:e_]) / 1e4
        total = vals.sum()
        toks = []; norms = []
        for c_, v_ in zip(cols, vals):
            t = sym2tok.get(genes[c_])
            if t is None: continue
            toks.append(t); norms.append(v_ / max(total, 1e-9) / sym2med[genes[c_]])
        order = np.argsort(-np.array(norms))
        return np.concatenate([[CLS], np.array(toks)[order][:4094], [EOS]])

    t0 = time.time()
    seqs = [tok_row(i) for i in range(n)]
    print("gf tokenized", round(time.time() - t0, 1), "s", flush=True)

    from transformers import BertForMaskedLM
    gf = BertForMaskedLM.from_pretrained(GFD + "Geneformer-V2-104M").to(dev).eval()
    cfg = gf.config; hd = cfg.hidden_size // cfg.num_attention_heads
    genc = gf.bert.encoder.layer

    def gf_embed(idxs, bs=8):
        out = []
        for b0 in range(0, len(idxs), bs):
            batch = [seqs[i] for i in idxs[b0:b0 + bs]]
            L = max(len(s) for s in batch)
            inp = np.full((len(batch), L), PAD, dtype=np.int64)
            mask = np.zeros((len(batch), L), dtype=np.int64)
            for r, s in enumerate(batch):
                inp[r, :len(s)] = s; mask[r, :len(s)] = 1
            with torch.no_grad():
                o = gf.bert(input_ids=torch.tensor(inp).to(dev), attention_mask=torch.tensor(mask).to(dev))
            h = o.last_hidden_state
            out.append(torch.stack([h[r, 1:len(batch[r]) - 1, :].mean(0) for r in range(len(batch))]).float().cpu())
        return torch.cat(out).numpy()

    ghs = []
    for li, L in enumerate(genc):
        attn = L.attention.self
        for h in range(cfg.num_attention_heads):
            a, b = h * hd, (h + 1) * hd
            sc = (attn.query.weight[a:b].pow(2).sum() + attn.key.weight[a:b].pow(2).sum()
                  + attn.value.weight[a:b].pow(2).sum() + L.attention.output.dense.weight[:, a:b].pow(2).sum()).item()
            ghs.append((sc, li, h))
    ghs.sort(); gnh = len(ghs)

    gref = {k: v.detach().clone() for k, v in gf.state_dict().items()}

    def gzero(items):
        with torch.no_grad():
            for _, li, h in items:
                L = genc[li]; attn = L.attention.self
                a, b = h * hd, (h + 1) * hd
                attn.query.weight[a:b] = 0; attn.key.weight[a:b] = 0; attn.value.weight[a:b] = 0
                L.attention.output.dense.weight[:, a:b] = 0

    conds = [("base", 0.0), ("rand_head_50", 0.50), ("rand_head_90", 0.90), ("mag_head_50", 0.50)]
    allidx = list(range(n))
    for name, pct in conds:
        gf.load_state_dict(gref)
        if pct > 0:
            rs = np.random.RandomState(123)
            if name.startswith("rand"):
                items = [ghs[i] for i in rs.choice(gnh, int(gnh * pct), replace=False)]
            else:
                items = ghs[:int(gnh * pct)]
            gzero(items)
        if state["budget"]["gpu_seconds"] > GPU_GUARD:
            state["not_assessed"].append({"model": "gf", "condition": name, "reason": "GPU budget guard hit (>2700s in stage)"})
            save_state(); break
        t0 = time.time()
        C = gf_embed(allidx)
        dt = time.time() - t0
        state["budget"]["gpu_seconds"] += dt
        print(f"gf {name} embedded {C.shape} in {dt:.0f}s", flush=True)
        np.save(OUT + f"up3_gf_{name}.npy", C.astype(np.float32))
        state.setdefault("embedding_files", {})[f"up3_gf_{name}.npy"] = [int(C.shape[0]), int(C.shape[1])]
        save_state()
        eval_and_store("gf", name, C, is_base=(name == "base"))
        del C
    gf.load_state_dict(gref)
    save_state()
    print("GF STAGE DONE", flush=True)

# ============== scFoundation ==============
if stage == "scf":
    dev = torch.device("cuda")
    sys.path.insert(0, "/home/ubuntu/BioRSC/backbone/scFoundation/model")
    from load import load_model_frommmf, gatherData
    gl = pd.read_csv(SFDIR + "OS_scRNA_gene_index.19264.tsv", sep="\t")
    sf_genes = gl.iloc[:, 0].astype(str).tolist(); sf_idx = {g: i for i, g in enumerate(sf_genes)}; n_sf = len(sf_genes)
    rows, cols = [], []
    for i, g in enumerate(genes):
        j = sf_idx.get(g)
        if j is not None: rows.append(i); cols.append(j)
    P = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (cols, rows)), shape=(n_sf, len(genes)))
    X2 = (P @ X.T).T.tocsr()
    print("mapped genes:", len(rows), flush=True)

    sfm, sfcfg = load_model_frommmf("/home/ubuntu/bior/scfoundation_hf/models.ckpt", key="cell")
    sfm.eval(); pad_id = sfcfg["pad_token_id"]
    slayers = sfm.encoder.transformer_encoder
    ids_all = torch.arange(19266, device=dev).unsqueeze(0)

    def sf_embed(idxs):
        out = []
        for i in idxs:
            s_, e_ = X2.indptr[i], X2.indptr[i + 1]
            row = np.zeros(n_sf, dtype=np.float32); row[X2.indices[s_:e_]] = X2.data[s_:e_]
            tc = float(row.sum())
            tmp = np.concatenate([row, np.array([4.0, np.log10(max(tc, 1e-6))], dtype=np.float32)])
            px = torch.tensor(tmp, dtype=torch.float32).unsqueeze(0).to(dev)
            lb = px > 0
            x, x_pad = gatherData(px, lb, pad_id)
            pg, _ = gatherData(ids_all.repeat(px.shape[0], 1), lb, pad_id)
            with torch.no_grad():
                h = sfm.token_emb(x.unsqueeze(2).float(), output_weight=0) + sfm.pos_emb(pg)
                ge = sfm.encoder(h, x_pad)
                ce = torch.cat([ge[:, -1, :], ge[:, -2, :], torch.max(ge[:, :-2, :], dim=1).values, ge[:, :-2, :].mean(dim=1)], dim=1)
            out.append(ce.float().cpu())
        return torch.cat(out).numpy()

    shs = []
    for li, L in enumerate(slayers):
        Wqkv = L.self_attn.in_proj_weight.data; Wo = L.self_attn.out_proj.weight.data
        for h in range(12):
            a, b = h * 64, (h + 1) * 64
            sc = (Wqkv[a:b].pow(2).sum() + Wqkv[768 + a:768 + b].pow(2).sum() + Wqkv[1536 + a:1536 + b].pow(2).sum() + Wo[:, a:b].pow(2).sum()).item()
            shs.append((sc, li, h))
    shs.sort(); shn = len(shs)

    def szero_h(items):
        with torch.no_grad():
            for _, li, h in items:
                L = slayers[li]; W = L.self_attn.in_proj_weight.data
                a, b = h * 64, (h + 1) * 64
                W[a:b] = 0; W[768 + a:768 + b] = 0; W[1536 + a:1536 + b] = 0
                bb = L.self_attn.in_proj_bias.data
                bb[a:b] = 0; bb[768 + a:768 + b] = 0; bb[1536 + a:1536 + b] = 0
                L.self_attn.out_proj.weight.data[:, a:b] = 0

    sref = {k: v.detach().clone() for k, v in sfm.state_dict().items()}
    conds = [("base", 0.0), ("rand_head_50", 0.50), ("rand_head_70", 0.70), ("rand_head_90", 0.90)]
    allidx = list(range(n))
    for name, pct in conds:
        sfm.load_state_dict(sref)
        if pct > 0:
            rs = np.random.RandomState(123)
            szero_h([shs[i] for i in rs.choice(shn, int(shn * pct), replace=False)])
        if state["budget"]["gpu_seconds"] > GPU_GUARD:
            state["not_assessed"].append({"model": "scf", "condition": name, "reason": "GPU budget guard hit (>2700s in stage)"})
            save_state(); break
        t0 = time.time()
        C = sf_embed(allidx)
        dt = time.time() - t0
        state["budget"]["gpu_seconds"] += dt
        print(f"scf {name} embedded {C.shape} in {dt:.0f}s", flush=True)
        np.save(OUT + f"up3_scf_{name}.npy", C.astype(np.float32))
        state.setdefault("embedding_files", {})[f"up3_scf_{name}.npy"] = [int(C.shape[0]), int(C.shape[1])]
        save_state()
        eval_and_store("scf", name, C, is_base=(name == "base"))
        del C
    sfm.load_state_dict(sref)
    save_state()
    print("SCF STAGE DONE", flush=True)

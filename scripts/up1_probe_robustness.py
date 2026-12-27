import os, json, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed

W = "/home/ubuntu/bior/work/"
GATES = "/home/ubuntu/BioRSC/gates/"
OUTJSON = GATES + "up1_probe_robustness.json"
NJOBS = 24
T0 = time.time()

C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
DIM_GRID = [64, 128, 256, 512]
SEEDS = [123, 456, 789, 101, 202, 303, 404, 505, 606, 707]
DEFAULT_C = 1.0
DEFAULT_DIM = 256
DEFAULT_SEED = 123

SCF_FILES = {
    "base": None,
    "rand_head_50": "compress_rand_head_50.npy",
    "rand_head_70": "compress_rand_head_70.npy",
    "rand_head_90": "compress_rand_head_90.npy",
    "rand_ffn_90": "compress_rand_ffn_90.npy",
    "mag_head_50": "compress_mag_head_50.npy",
    "mag_head_70": "compress_mag_head_70.npy",
}
GF_FILES = {
    "base": "gf_base_emb.npy",
    "rand_head_50": "gf_rand_head_50.npy",
    "rand_head_70": "gf_rand_head_70.npy",
    "rand_head_90": "gf_rand_head_90.npy",
    "rand_ffn_90": "gf_rand_ffn_90.npy",
    "mag_head_50": "gf_mag_head_50.npy",
    "mag_head_70": "gf_mag_head_70.npy",
}
CORE_CONDS = ["base", "rand_head_50", "rand_head_70", "rand_head_90"]
ALL_CONDS = list(SCF_FILES.keys())


def load_labels():
    d = np.load(W + "stepB_scf_embeddings.npz", allow_pickle=True)
    return d["labels"].astype(str), d["types"].astype(str), d["idx"]


def load_embedding(model, cond):
    if model == "scf":
        if cond == "base":
            d = np.load(W + "stepB_scf_embeddings.npz", allow_pickle=True)
            return np.asarray(d["C"])
        return np.load(W + SCF_FILES[cond])
    return np.load(W + GF_FILES[cond])


def boot_ci(per, lp, n=500):
    # class-level bootstrap, 500x, RandomState(0), as in geneformer_sweep.score
    rng = np.random.RandomState(0)
    cls = np.unique(lp)
    bs = np.empty(n)
    for i in range(n):
        c = rng.choice(cls, size=len(cls), replace=True)
        bs[i] = per[np.isin(lp, c)].mean()
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def prep_pca(Cmat, dim):
    Z = StandardScaler().fit_transform(Cmat)          # fit on all 3650 cells (transductive)
    Z = PCA(n_components=dim, random_state=0).fit_transform(Z)  # fit on all cells (transductive)
    return Z


def per_logistic(Zp, lp, Cval, cv_seed, max_iter=2000):
    skf = StratifiedKFold(5, shuffle=True, random_state=cv_seed)
    per = np.zeros(len(lp), dtype=bool)
    for tr, te in skf.split(Zp, lp):
        clf = LogisticRegression(max_iter=max_iter, C=Cval)
        clf.fit(Zp[tr], lp[tr])
        per[te] = clf.predict(Zp[te]) == lp[te]
    return per


def per_centroid(Zp, lp, cv_seed):
    Zn = Zp / (np.linalg.norm(Zp, axis=1, keepdims=True) + 1e-12)
    skf = StratifiedKFold(5, shuffle=True, random_state=cv_seed)
    per = np.zeros(len(lp), dtype=bool)
    for tr, te in skf.split(Zn, lp):
        cc = sorted(set(lp[tr]))
        M = np.stack([Zn[tr][lp[tr] == c].mean(0) for c in cc])
        M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
        pred = np.array(cc)[(Zn[te] @ M.T).argmax(1)]
        per[te] = pred == lp[te]
    return per


def per_logistic_exp2_variant(Zp, lp, cv_seed):
    # exp2_probe_upgrade.logistic_acc pipeline that produced scF base 0.179365:
    # L2-normalized PCA features + per-fold StandardScaler + LR(C=1.0, max_iter=1000)
    Zn = (Zp / (np.linalg.norm(Zp, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
    skf = StratifiedKFold(5, shuffle=True, random_state=cv_seed)
    per = np.zeros(len(lp), dtype=bool)
    for tr, te in skf.split(Zn, lp):
        sc = StandardScaler().fit(Zn[tr])
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(sc.transform(Zn[tr]), lp[tr])
        per[te] = clf.predict(sc.transform(Zn[te])) == lp[te]
    return per


def task_grid(model, cond, dim, lp, pert):
    Cmat = load_embedding(model, cond)
    Zp = prep_pca(Cmat, dim)[pert]
    out = {}
    for Cval in C_GRID:
        per = per_logistic(Zp, lp, Cval, DEFAULT_SEED)
        out[str(Cval)] = {"acc": float(per.mean()), "ci95": boot_ci(per, lp)}
    return model, cond, dim, out


def task_seed(model, cond, seed, lp, pert):
    Cmat = load_embedding(model, cond)
    Zp = prep_pca(Cmat, DEFAULT_DIM)[pert]
    per = per_logistic(Zp, lp, DEFAULT_C, seed)
    return model, cond, seed, {"acc": float(per.mean()), "ci95": boot_ci(per, lp)}


def task_probe(model, cond, probe, lp, pert):
    Cmat = load_embedding(model, cond)
    Zp = prep_pca(Cmat, DEFAULT_DIM)[pert]
    skf = StratifiedKFold(5, shuffle=True, random_state=DEFAULT_SEED)
    per = np.zeros(len(lp), dtype=bool)
    for tr, te in skf.split(Zp, lp):
        if probe == "knn15":
            clf = KNeighborsClassifier(n_neighbors=15)
        elif probe == "mlp128":
            clf = MLPClassifier(hidden_layer_sizes=(128,), max_iter=1000, random_state=123)
        elif probe == "ridge":
            clf = RidgeClassifier(alpha=1.0)
        else:
            raise ValueError(probe)
        clf.fit(Zp[tr], lp[tr])
        per[te] = clf.predict(Zp[te]) == lp[te]
    return model, cond, probe, {"acc": float(per.mean()), "ci95": boot_ci(per, lp)}


def sanity_centroid(lp, pert):
    out = {}
    for model, cv_seed in [("scf", 123), ("gf", 0)]:
        Cmat = load_embedding(model, "base")
        Z = prep_pca(Cmat, DEFAULT_DIM)
        Zp = Z[pert]
        per = per_centroid(Zp, lp, cv_seed)
        out[model] = {"base_centroid_cv%d" % cv_seed: float(per.mean()),
                      "ci95": boot_ci(per, lp)}
        # delta table at the same seed (core conditions)
        for cond in CORE_CONDS[1:]:
            Cc = load_embedding(model, cond)
            Zc = prep_pca(Cc, DEFAULT_DIM)[pert]
            pc = per_centroid(Zc, lp, cv_seed)
            out[model][cond + "_centroid_cv%d" % cv_seed] = float(pc.mean())
    return out


def main():
    labs, typs, idx = load_labels()
    pert = typs == "pert"
    lp = labs[pert]
    assert int(pert.sum()) == 3150 and len(set(lp)) == 105

    res = {
        "meta": {
            "script": "up1_probe_robustness.py",
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "host": "ubuntu@223.107.73.4",
            "n_pert_cells": 3150, "n_classes": 105, "chance": 1.0 / 105,
            "scf_base_source": "stepB_scf_embeddings.npz key 'C' (3650x3072); no 'emb' key exists",
            "scf_conditions": SCF_FILES, "gf_conditions": GF_FILES,
            "probe_definition": "exp1d_logistic_probe.score_logistic: StandardScaler(all 3650) -> PCA(n_components, random_state=0)(all 3650) -> LogisticRegression(max_iter=2000, C=Cval) fit inside each StratifiedKFold(5, shuffle, random_state=cv_seed) fold; accuracy pooled over held-out.",
            "pca_fit": "TRANSDUCTIVE (scaler and PCA fit on all 3650 cells before the fold split; label-free) - identical to exp1d/exp1b/geneformer_sweep; no fold-internal refit in the grid/seed/probe-family sweeps.",
            "bootstrap": "class-level bootstrap 500x, RandomState(0), percentile 2.5/97.5 (geneformer_sweep.score protocol); computed for every accuracy cell.",
            "grid_default_seed": DEFAULT_SEED, "seed_table_config": {"C": DEFAULT_C, "pca": DEFAULT_DIM},
            "third_probe_representation": "same StandardScaler->PCA-256 (transductive) features; classifier fit inside each StratifiedKFold(5, shuffle, random_state=123) fold; kNN k=15 euclidean; MLP hidden=(128,) max_iter=1000 random_state=123, other MLP params sklearn defaults; Ridge alpha=1.0",
            "n_jobs": NJOBS,
        },
        "sanity_anchor": {},
        "grid": {"scf": {}, "gf": {}},
        "seed_table": {"scf": {}, "gf": {}},
        "probe_family": {"scf": {}, "gf": {}},
        "pipeline_variants": {"scf": {}, "gf": {}},
        "verdict": {},
    }

    # ---------- Phase 0: weak centroid anchors
    print("PHASE0 centroid anchors", flush=True)
    res["sanity_anchor"]["weak_centroid"] = sanity_centroid(lp, pert)
    scf_w = res["sanity_anchor"]["weak_centroid"]["scf"]
    print("scf centroid base cv123:", scf_w["base_centroid_cv123"], scf_w["ci95"], flush=True)
    print("gf centroid base cv0:", res["sanity_anchor"]["weak_centroid"]["gf"]["base_centroid_cv0"], flush=True)

    # ---------- Phase 1: grid
    print("PHASE1 grid tasks", flush=True)
    tasks = [(m, c, d) for m in ["scf", "gf"] for c in ALL_CONDS for d in DIM_GRID]
    print("n grid tasks:", len(tasks), flush=True)
    t1 = time.time()
    gres = Parallel(n_jobs=NJOBS, backend="loky")(delayed(task_grid)(m, c, d, lp, pert) for (m, c, d) in tasks)
    for m, c, d, out in gres:
        res["grid"][m].setdefault(c, {})[str(d)] = out
    print("grid done", round(time.time() - t1, 1), "s", flush=True)
    json.dump(res, open(OUTJSON, "w"), indent=1)

    # ---------- Phase 2: 10 fold seeds at default config
    print("PHASE2 seed table", flush=True)
    t1 = time.time()
    stasks = [(m, c, s) for m in ["scf", "gf"] for c in CORE_CONDS for s in SEEDS]
    sres = Parallel(n_jobs=NJOBS, backend="loky")(delayed(task_seed)(m, c, s, lp, pert) for (m, c, s) in stasks)
    for m, c, s, out in sres:
        res["seed_table"][m].setdefault(c, {})[str(s)] = out
    print("seeds done", round(time.time() - t1, 1), "s", flush=True)
    json.dump(res, open(OUTJSON, "w"), indent=1)

    # ---------- Phase 3: probe family at default PCA-256 / cv 123
    print("PHASE3 probe family", flush=True)
    t1 = time.time()
    ptasks = [(m, c, p) for m in ["scf", "gf"] for c in ALL_CONDS for p in ["knn15", "mlp128", "ridge"]]
    pres = Parallel(n_jobs=NJOBS, backend="loky")(delayed(task_probe)(m, c, p, lp, pert) for (m, c, p) in ptasks)
    for m, c, p, out in pres:
        res["probe_family"][m].setdefault(p, {})[c] = out
    print("probe family done", round(time.time() - t1, 1), "s", flush=True)
    json.dump(res, open(OUTJSON, "w"), indent=1)

    # ---------- Phase 4: pipeline variants at default config (anchor provenance check)
    print("PHASE4 pipeline variants", flush=True)
    for model in ["scf", "gf"]:
        for cond in CORE_CONDS:
            Cmat = load_embedding(model, cond)
            Z = prep_pca(Cmat, DEFAULT_DIM)
            Zp = Z[pert]
            for cv in [0, 123]:
                per = per_logistic_exp2_variant(Zp, lp, cv)
                res["pipeline_variants"][model].setdefault(cond, {})["exp2_variant_cv%d" % cv] = {
                    "acc": float(per.mean()), "ci95": boot_ci(per, lp)}
    json.dump(res, open(OUTJSON, "w"), indent=1)

    # ---------- Phase 5: verdicts
    v = {}

    def grid_delta(model, cond, Cval, dim):
        b = res["grid"][model]["base"][str(dim)][str(Cval)]["acc"]
        a = res["grid"][model][cond][str(dim)][str(Cval)]["acc"]
        return a - b

    scf_cfg = []
    not_adj = []
    not_adj_tol = []
    min_delta = {"rand_head_50": 9.0, "rand_head_70": 9.0, "rand_head_90": 9.0}
    for dim in DIM_GRID:
        for Cval in C_GRID:
            row = {"C": Cval, "dim": dim}
            for cond in ["rand_head_50", "rand_head_70", "rand_head_90"]:
                dlt = grid_delta("scf", cond, Cval, dim)
                row[cond + "_delta"] = dlt
                min_delta[cond] = min(min_delta[cond], dlt)
            scf_cfg.append(row)
            if row["rand_head_50_delta"] > 0 or row["rand_head_70_delta"] > 0:
                not_adj.append({"C": Cval, "dim": dim,
                                "rand_head_50_delta": row["rand_head_50_delta"],
                                "rand_head_70_delta": row["rand_head_70_delta"]})
            if row["rand_head_50_delta"] > 0.003 or row["rand_head_70_delta"] > 0.003:
                not_adj_tol.append({"C": Cval, "dim": dim,
                                    "rand_head_50_delta": row["rand_head_50_delta"],
                                    "rand_head_70_delta": row["rand_head_70_delta"]})

    gf_cfg = []
    gf_pos = []
    for dim in DIM_GRID:
        for Cval in C_GRID:
            row = {"C": Cval, "dim": dim}
            for cond in ["rand_head_50", "rand_head_70", "rand_head_90"]:
                row[cond + "_delta"] = grid_delta("gf", cond, Cval, dim)
            gf_cfg.append(row)
            if any(row[c + "_delta"] > 0 for c in ["rand_head_50", "rand_head_70", "rand_head_90"]):
                gf_pos.append({"C": Cval, "dim": dim})

    v["scf_grid_configs"] = scf_cfg
    v["gf_grid_configs"] = gf_cfg
    v["artifact_adjudication_holds_across_grid"] = len(not_adj) == 0
    v["configs_where_weak_gain_not_adjudicated"] = not_adj
    v["configs_where_weak_gain_not_adjudicated_tol_0.003"] = not_adj_tol
    v["scf_grid_min_delta"] = min_delta
    v["gf_configs_with_any_positive_delta"] = gf_pos

    # seed distribution at default config
    seed_stats = {"scf": {}, "gf": {}}
    for model in ["scf", "gf"]:
        bases = np.array([res["seed_table"][model]["base"][str(s)]["acc"] for s in SEEDS])
        seed_stats[model]["base_mean"] = float(bases.mean())
        seed_stats[model]["base_sd"] = float(bases.std(ddof=1))
        seed_stats[model]["base_min"] = float(bases.min())
        seed_stats[model]["base_max"] = float(bases.max())
        seed_stats[model]["n_seeds"] = len(SEEDS)
        stable = 0
        for cond in ["rand_head_50", "rand_head_70", "rand_head_90"]:
            a = np.array([res["seed_table"][model][cond][str(s)]["acc"] for s in SEEDS])
            d = a - bases
            seed_stats[model][cond] = {"acc_mean": float(a.mean()), "delta_mean": float(d.mean()),
                                       "delta_sd": float(d.std(ddof=1)),
                                       "delta_min": float(d.min()), "delta_max": float(d.max()),
                                       "n_seeds_nonnegative_delta": int((d >= 0).sum()),
                                       "n_seeds_positive_delta": int((d > 0).sum())}
        ok = 0
        for s in SEEDS:
            if all(res["seed_table"][model][c][str(s)]["acc"] < res["seed_table"][model]["base"][str(s)]["acc"]
                   for c in ["rand_head_50", "rand_head_70", "rand_head_90"]):
                ok += 1
        seed_stats[model]["n_seeds_all_head_conditions_below_base"] = ok
    v["seed_spread"] = seed_stats

    # probe family verdict
    pf = {}
    for model in ["scf", "gf"]:
        for p in ["knn15", "mlp128", "ridge"]:
            base = res["probe_family"][model][p]["base"]["acc"]
            dd = {}
            for cond in ["rand_head_50", "rand_head_70", "rand_head_90"]:
                dd[cond] = res["probe_family"][model][p][cond]["acc"] - base
            pf["%s_%s" % (model, p)] = {"base": base, "deltas": dd,
                                        "all_head_below_base": bool(all(x < 0 for x in dd.values()))}
    v["probe_family_summary"] = pf
    third_ok = all(pf["%s_%s" % (m, p)]["all_head_below_base"] for m in ["scf", "gf"] for p in ["knn15", "mlp128"])
    v["third_probe_replicates"] = bool(third_ok)
    v["adjudication_holds_across_seeds"] = all(
        seed_stats[m]["n_seeds_all_head_conditions_below_base"] == len(SEEDS) for m in ["scf", "gf"])

    res["verdict"] = v
    res["meta"]["elapsed_sec"] = round(time.time() - T0, 1)
    res["meta"]["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    res["meta"]["status"] = "COMPLETE"
    json.dump(res, open(OUTJSON, "w"), indent=1)
    print("DONE", round(time.time() - T0, 1), "s", flush=True)
    print("ADJ_GRID:", v["artifact_adjudication_holds_across_grid"], "not_adj:", len(not_adj),
          "third:", v["third_probe_replicates"], flush=True)


if __name__ == "__main__":
    main()

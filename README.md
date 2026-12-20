# BioRSC — Perturbation-Preserving Structural Compression

Remote workspace: `/home/ubuntu/BioRSC` (host 223.107.73.4:2003, GPU1 only; GPU0 is the strata service).

**Question**: can experimentally measured, cell-context-specific perturbation-response
fidelity constrain which internal Transformer structures (attention heads / FFN channels)
are removed during continued training of a single-cell foundation model (scFM), with
physical compaction and end-to-end cost accounting?

## Status (2026-12-20)

- Gate 1 (does the backbone predict held-out perturbation responses?): **FAIL** on the first
  probe (Geneformer-V2-104M gene-token embedding -> Ridge -> response delta, 5-fold by
  perturbation, Norman 2019 GSE133344, 101/105 perturbations mapped).
  - uncentered PCC 0.5285 vs train-mean baseline 0.5278; permutation p=0.685
  - perturbation-specific (centered) PCC ~0.01, discrimination top-1 0.0495 (=chance)
  - full numbers: `gates/gate1_result.json`, `gates/gate1_result2.json`
- Gate 2 (BioRSC vs matched-compute baselines) / Gate 3 (end-to-end compaction cost):
  NOT STARTED — blocked by Gate 1 per protocol.

## Layout

```
BioRSC/
├─ README.md
├─ data/      -> symlinks (norman GSE133344; geneformer_hf V2-104M + gc104M dicts)
├─ scripts/   -> gate1_prep.py, gate1_fix_means.py, gate1_probe.py, gate1_probe2.py
├─ results/   -> norman_gate1.npz (105 x 33694 delta matrix), gate1 artifacts
├─ gates/     -> gate1_result.json, gate1_result2.json
├─ logs/      -> gate1_prep.log, gate1_probe.log, gate1_probe2.log
├─ src/       -> core implementation (empty; next)
├─ configs/   -> experiment configs (empty)
└─ docs/      -> notes (empty)
```

## Environment

- `/home/ubuntu/venv`: python 3.12, torch 2.6.0+cu124, transformers 4.57.6, accelerate 1.16.0,
  peft 0.22.0, datasets 3.6.0, huggingface_hub 0.36.2 (pinned), anndata, loompy, scanpy, seaborn, tdigest
- model: `/home/ubuntu/bior/geneformer_hf/Geneformer-V2-104M` (BertForMaskedLM, 104.39M params,
  hidden 768, 12 layers, 12 heads, FFN 3072, vocab 20275); vocab == token_dictionary_gc104M (20275)
- network: hf-mirror.com works; huggingface.co / github.com / pypi geneformer 包 blocked from remote

## Next

1. Stronger Gate 1 (before accepting FAIL): condition-sensitive adaptation of Geneformer
   (control-cell context + perturbed gene embedding, PertAdapt/GEARS-style) — GPU1 a few hours.
2. If Gate 1 still fails: per protocol, stop BioRSC; re-scope to evaluation/diagnostic paper.

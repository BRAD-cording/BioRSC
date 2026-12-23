# exp5 scGPT arm — methods note

## Checkpoint source & version
- Package: `scgpt` 0.2.4 (PyPI, installed with `--no-deps` into /home/ubuntu/venv; missing transitive deps installed selectively: ipython; torchtext installed `--no-deps` but stubbed at runtime — see deviations).
- Checkpoint: obtained via hf-mirror.com (direct huggingface.co unreachable from this host; `hustscgyx/scGPT` does not exist on the hub).
  - Primary files: HF repo `MohamedMabrouk/scGPT` — `best_model.pt` (173 tensors, 207,861,754 bytes) + `vocab.json` (60,697 tokens; `<pad>`=60694, `<cls>`=60695, `<eoc>`=60696) + `args.json` (embsize 512, nheads 8, d_hid 512, nlayers 12, n_layers_cls 3, dropout 0.2, pad_value -2, input_emb_style continuous). Saved to `/home/ubuntu/bior/scgpt_ckpt/`.
  - Cross-check: HF repo `tdc/scGPT` `scgpt_gh_repo_original_model.bin` is byte-identical in weights (max abs diff 0.000000 on encoder.embedding and layer-0 Wqkv) — the mirror chain MohamedMabrouk → apliko → tdc carries one weight set.
  - The official scGPT model zoo (bowang-lab README) points to Google Drive, which is network-unreachable from this host (curl 000/timeout). No further acquisition route available within the 2-attempt budget.
- Model config inferred from `args.json`, matching the official `scgpt.tasks.cell_emb.embed_data` construction exactly (ntoken=len(vocab), n_cls=1, do_mvc=True, use_fast_transformer=False).
- Weight-load verification: `load_pretrained` loaded all encoder/transformer/value/mvc/decoder tensors; post-load max abs diff vs checkpoint tensors = 0.0 (checked in_proj_weight and gene embedding).

## Embedding path & pooling
- Followed the official pipeline (`scgpt.tasks.cell_emb.get_batch_cell_embeddings`): per cell, `<cls>` token (id 60695) inserted at position 0 with value = pad_value (-2); non-zero genes (restricted to the 29,900/33,694 symbols present in the vocab) in matrix column order; official `DataCollator` with `do_binning=True` (per-cell quantile binning, n_bins=51), `max_length=1200`, `sampling=True`, `keep_first_n_tokens=1`; padding mask = gene id == pad id; embedding = `_encode(...)` output at position 0 (CLS readout, `cell_emb_style="cls"`); final L2 normalization across cells (official convention).
- Mean-pooling over non-pad positions was also tested as a fallback (task-permitted): identical chance-level result (cos similarity between cells 0.9998), so CLS readout was kept as the official choice.

## Surgery attribute paths (documented from named_modules)
- Encoder = `nn.TransformerEncoder` of 12 × `nn.TransformerEncoderLayer(512, 8 heads, d_ff=512, batch_first=True)` (non-flash backend).
- Attention heads (96 = 12 layers × 8 heads, head_dim 64): zeroed `transformer_encoder.layers.{li}.self_attn.in_proj_weight` rows [h*64:(h+1)*64] (Q), [512+h*64 : 512+(h+1)*64] (K), [1024+h*64 : 1024+(h+1)*64] (V), same slices of `.in_proj_bias`, and `.self_attn.out_proj.weight[:, h*64:(h+1)*64]`. (Checkpoint stores fused `self_attn.Wqkv.*`; `load_pretrained` renames Wqkv→in_proj_ for the non-flash backend.)
- FFN channels (6,144 = 12 layers × 512): zeroed `transformer_encoder.layers.{li}.linear1.weight[c]`, `.linear1.bias[c]`, `.linear2.weight[:, c]`.
- Importance scoring mirrors compress_sweep.py: head = sum of squared norms of Q/K/V head slices + out_proj head columns; FFN channel = squared norm of linear1 row + linear2 column. Random selection `np.random.RandomState(123)` consumed sequentially across conditions in sweep order; magnitude = ascending squared-norm rank. Zeroing under `torch.no_grad()`, in place; weights restored between conditions via a cloned `state_dict`.

## Deviations from official scGPT inference convention
1. **Input values**: log1p-CP10K normalized expression (task requirement) instead of raw counts. The official binning is per-cell quantile binning of non-zero values — rank-based and therefore invariant to the monotone CP10K/log1p transform up to per-cell scaling, so binned inputs are distributionally equivalent.
2. **Non-flash backend**: flash-attn not installed; used the package's pure-PyTorch `nn.TransformerEncoder` path (README states weights load equivalently across CPU/GPU/flash backends via `load_pretrained`).
3. **torchtext stub**: torchtext's compiled extension is ABI-incompatible with torch 2.6 (`undefined symbol`); it is only needed by `scgpt.tokenizer` (unused here), so a minimal `sys.modules` stub was injected before `import scgpt`.
4. **Cached tokenization**: the official collator mutates example expressions (binning) and re-samples (`torch.randperm`) per call. Tokenization was therefore performed ONCE with seeds (torch/np) = 0 and the collated batches reused across all 11 conditions, guaranteeing identical inputs and cross-condition parity (the ablation effect is then purely the surgery).
5. **n_cls=1** in model construction (as in official `embed_data`): the checkpoint's `cls_decoder.out_layer` (177 classes, Tabula-Sapiens-era classifier head) is not loaded; it is unused by the embedding path.

## Sanity anchor & degeneracy finding (IMPORTANT)
- Base (unablated) accuracy = **0.0092** (95% CI 0.0069–0.0119) — at the 105-way chance level (0.0095). All 10 ablation conditions also land at chance (0.0076–0.0143); logistic strong probe likewise (0.0092–0.0117). Ablations produce no signal because there is no signal to remove.
- Extensive debugging (scripts exp5_diag*.py, logs retained) established this is NOT a wiring error:
  - weights load bit-exact (max diff 0.0); vocab match 29,900/33,694 genes (88.8%); 0 all-zero cells; tokenization matches the official collator.
  - cell-embedding pairwise cosine ≈ 0.9997 (near-constant embeddings); fp16/fp32 and CLS/mean-pool all equivalent.
  - synthetic extreme cells (housekeeping vs immunoglobulin gene sets) are no more separable under this checkpoint (cos 0.889) than under a randomly-initialized same-architecture control (cos 0.891).
  - embeddings correlate with no technical covariate (max |r| = 0.076 with detected-gene count) and show flat perturbation-class variance (eta² max 0.041), while the input expression space itself carries class structure (expression-PCA eta² max 0.26) — i.e. the probe could detect signal if the model encoded any.
  - checkpoint biases are non-zero (trained at some point), yet functional behavior is indistinguishable from random.
- **Conclusion**: the only scGPT weights reachable from this host (mirror chain of one identical weight set, no version metadata) produce degenerate cell embeddings. The scGPT arm results are reported for completeness but are unusable as a model-quality measurement; recommend dropping the scGPT arm from the study or re-acquiring the official whole-human checkpoint (Google Drive model zoo) from a network where drive.google.com is reachable, then re-running `/home/ubuntu/bior/work/exp5_scgpt_sweep.py` unchanged.

## Outputs
- `/home/ubuntu/bior/work/exp5_scgpt_result.json` — 11 centroid conditions [acc, lo, hi] (cv_seed 123, 500× class bootstrap, rng 0) + `logistic` block (base, rand_head_50/70/90, mag_ffn_70).
- `/home/ubuntu/bior/work/exp5_emb_{cond}.npy` — 11 per-condition embeddings (3,650 × 512, L2-normalized).
- `/home/ubuntu/bior/logs/exp5_scgpt.log` — full run log (authoritative).
- `/home/ubuntu/bior/logs/exp5_scgpt_run1_invalid_inputdrift.log` — archived first run (same numbers; kept for audit).
- Script: `/home/ubuntu/bior/work/exp5_scgpt_sweep.py`; diagnostics: `/home/ubuntu/bior/work/exp5_diag*.py`.

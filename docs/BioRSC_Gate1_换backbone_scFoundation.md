# BioRSC Gate 1 — 换 backbone 尝试：scFoundation

**缘由**：Geneformer-V2-104M 两次 Gate 1（Ridge 探针 / PertAdapt 风格条件化 Adapter）均 FAIL。
按用户指示「不过的话就换能过 gate 的」→ 换 PertAdapt 原文使用的 **scFoundation**（全基因谱 backbone，19266 基因）。

## 先复核：PertAdapt 标准口径下 Geneformer 也不行

按 PertAdapt 论文的评测口径（top-20 DE 基因上的 MSE/Pearson，pseudobulk 表达 = ctrl_mean + Δ）重算 Geneformer Ridge 探针（101 扰动，5 折）：

| 方法 | MSE(top-20 DE) ↓ | Pearson(top-20 DE) ↑ | MSE(全基因) | Pearson(全基因) |
|---|---|---|---|---|
| no-change | 0.23764 | 0.89728 | 0.00077 | 0.99605 |
| train-mean | **0.18495** | **0.91669** | 0.00053 | 0.99713 |
| Ridge α=1e4 | 0.18854 | 0.91555 | 0.00055 | 0.99707 |

ridge vs train-mean 的 top-20 MSE 配对 Wilcoxon **p=1.2e-6（更差）** → 标准口径下同样 FAIL。

## 换 backbone：scFoundation（进行中）

| 项 | 状态 |
|---|---|
| checkpoint | `genbio-ai/scFoundation/models.ckpt` **1.43 GB** 已经从 hf-mirror 下载到 `/home/ubuntu/bior/scfoundation_hf/` |
| 代码 | 官方 GitHub `biomap-research/scFoundation` → `model/`（含 pretrainmodels、load.py、get_embedding.py）已传到 `/home/ubuntu/BioRSC/backbone/scFoundation/model/` + `OS_scRNA_gene_index.19264.tsv` |
| 依赖 | 补装 `local-attention`（einops 0.8.2 已有） |
| 冒烟 | ✅ `load_model_frommmf` 加载成功：**119.25M 参数**，encoder 12 层 × 768 hidden × 12 头，gene_num **19266**，rawcount=True，model=mae_autobin |
| 下一步 | 用 scFoundation 的 gene list 对 Norman 数据做 gene selection → 取 cell embedding → 搭 PertAdapt 风格 adapter（含 GO 掩码/相似度掩码）→ 判 Gate 1 |

**说明**：scFoundation 输入是 19,266 个基因的 raw counts 向量（固定 seq_len），与 Geneformer 的 token 序列不同；
`get_embedding.py` 里的 `main_gene_selection` 可用于把表达矩阵对齐到 `OS_scRNA_gene_index.19264.tsv`。

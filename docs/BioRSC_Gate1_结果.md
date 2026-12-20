# BioRSC Gate 1 实施结果（2026-12-20）

**问题**：Geneformer-V2-104M 的扰动响应预测是否显著优于 no-change / 均值基线？
**数据**：GSE133344（Norman 2019, K562 CRISPRa Perturb-seq），filtered matrix 33,694 基因 × 111,668 细胞
**准备**：guide_identity 解析 → 单基因扰动 105 个（≥20 cells），NegCtrl 细胞 11,855 个；log1p(1e4·count/total) 归一化；Δ = 扰动组均值 − 对照均值（105 × 33,694）
**模型**：Geneformer-V2-104M `word_embeddings`（20275×768）取扰动基因 token 向量 → Ridge → Δ（33,694 维）
**划分**：按扰动 5 折交叉验证（非随机切细胞）；101/105 个扰动基因可映射到 gc104M 词典（缺 C19orf26 / C3orf72 / ELMSAN1 / KIAA1804）
**指标**：逐扰动 PCC、top-50 |Δ| 重叠、MSE、top-1% 符号一致率、标签置换检验（200 次）

## 结果

| 方法 | 逐扰动 PCC | top-50 重叠 | MSE | top-1% 符号 |
|---|---|---|---|---|
| no-change（Δ=0） | — | — | 0.000774 | — |
| **train-mean baseline** | **0.5278** | **0.3390** | **0.0005465** | — |
| Ridge α=1 | 0.4428 | 0.2737 | 0.0006318 | 0.8049 |
| Ridge α=100 | 0.4669 | 0.2855 | 0.0006033 | 0.8147 |
| Ridge α=1000 | 0.5166 | 0.3202 | 0.0005542 | 0.8299 |
| Ridge α=10000（最优） | 0.5285 | 0.3376 | 0.0005452 | 0.8357 |

**标签置换检验（α=10000）**：obs PCC 0.52848，null mean 0.52893 ± 0.00136，**p=0.685** → 与随机标签无差别。

**去中心化（扰动特异成分 = Δ − 跨扰动均值，占方差 69.5%）**：
- Ridge 最优 α=1000：PCC ≈ 0.0085（perm p=0.03，但效应量≈0）；α=10000 → PCC −0.126
- 判别力 top-1 = 0.0495（= 1/20，正好随机水平）
- MSE 0.000554（α=1000）> 去中心化后 no-change 0.000534 → **预测反而更差**

## 判定：Gate 1 **FAIL**

按事前冻结的过线标准（PCC 显著高于基线 + 置换 p<0.05 + MSE < no-change + 重叠率 > 基线）：
- PCC 0.5285 ≤ train-mean 基线 0.5278 → **不高于**
- 置换 p=0.685 → **不显著**
- MSE 0.0005452 只比 mean baseline 低 0.2%，且去中心化后 MSE 高于 no-change
- top-50 重叠 0.3376 < 基线 0.3390
- 判别力 = 随机

**结论**：以「Geneformer 基因 token 嵌入 → Ridge」这一探针，backbone 对 held-out 扰动响应**没有可检出信号**（能学到的只有「跨扰动共享的平均响应」）。**按协议：Gate 1 未过 → BIO-RSC 机制 gap 未能坐实 → 不进入 Gate 2/3 → 不能推导出绝对 novelty。**

## 过程中的 bug（已修）
1. 第一次跑 `means = G @ X` 得到的是「求和」不是「均值」→ Δ 最大 9702（应 ~5.8）。修：`sums / counts[:,None]` 重算，Δ sd 从 188.9 → 0.02746。**故第一次的 PCC 0.997 全废，已弃用。**
2. 4/105 扰动基因在 gc104M 词典中无 ENSG 映射（C19orf26、C3orf72、ELMSAN1、KIAA1804）→ 丢弃，剩 101。

## 局限（必须一起说）
- **只测了一种探针**：静态 gene-token 嵌入的线性探针。没有做「上下文条件化的 backbone 微调」（如 PertAdapt 式 condition-sensitive adaptation、GEARS 式结构），因此**不能断言「所有 scFM 都不能预测扰动」**——只能说「这个 backbone 的 gene embedding 线性探针不行」。
- 数据仅 Norman 2019 K562 CRISPRa 一个数据集；GSE161824/A549 未跑（时间）。
- 评估用全基因 PCC 与 top-50 重叠，未用 scPerturBench 的 E-distance / DE 分类指标。

## 下一步可选（需用户拍板）
1. **换更强的适配**（给 backbone 一次公平机会）：在 Geneformer 上加扰动条件化头，用 control 细胞上下文 + perturbed gene embedding 微调（PertAdapt / GEARS 风格），再判 Gate 1。成本：GPU1 数小时~1 天。
2. **判定 gate 1 结论成立**：BIO-RSC 机制 gap 不成立，按文档 §6 收窄为评测/诊断型论文，或换题。
3. 换 backbone（scGPT 官方 checkpoint 在 Google Drive 不可达；可用 RegFormer 等，需再找可下载源）。

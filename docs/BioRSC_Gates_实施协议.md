# BioRSC Gate 1/2/3 实施协议（事前冻结）

**日期**：2026-12-20 · **Backbone**：Geneformer-V2-104M（BertForMaskedLM，12 层 × 12 头，hidden 768，FFN 3072，104.4M）
**远程**：ubuntu@223.107.73.4:2003，`~/bior`，CUDA_VISIBLE_DEVICES=1（GPU0=strata 不动）

---

## Gate 1 — backbone 真会预测扰动吗？（先做，一票否决）

**数据**：GSE133344（Norman 2019, K562 CRISPRa Perturb-seq），filtered matrix 33,694 基因 × 111,668 细胞；guide_identity → 单基因扰动（≥20 cells）+ NegCtrl 作对照。
**任务**：给定扰动基因，预测相对 control 的平均 log1p(1e4-归一化) 表达差向量 Δ（33,694 维）。**按扰动（基因）划分 5 折**，不按细胞随机切。
**模型**：Geneformer-V2-104M 的 gene-token embedding（768 维）→ Ridge → Δ。
**基线**：① no-change（预测 Δ=0）；② train-mean（训练集各基因平均 Δ）。
**指标**：逐扰动 PCC（预测 Δ vs 真 Δ，跨 33,694 基因）；top-50 |Δ| 重叠率；MSE；top-1% DE 符号一致率；200 次标签置换检验。
**过线（事前写死）**：
- 逐扰动 PCC 均值 **显著高于 train-mean 基线**（配对 Wilcoxon p<0.05）且 **置换检验 p<0.05**；
- MSE < no-change MSE（即 R²>0）；
- top-50 重叠率 > train-mean 基线。
**不过 → 停止 BioRSC 方向**（按文档 §6 收窄或改做评测/诊断型论文）。

## Gate 2 — 生物约束是否真比通用损失强？（核心消融）

**待 Gate 1 过线后启动。** 同一个 backbone，同一算力预算、同最终稀疏度。
对照：① 通用 auxiliary-loss 剪枝（同粒度、同 loss 权重）；② GASP 式自适应门 + 结构重建；③ FASP 式群体约束 head 剪枝；④ magnitude/Taylor/Fisher；⑤ 随机剪枝。
**指标**：held-out 扰动保真度（PCC / DE overlap / 扰动区分度）+ 稀有细胞群 recall + 参数/FLOPs。
**过线**：BioRSC 在**匹配算力**下同时不劣于最优通用基线且在生物效用上占优（或 Pareto 占优）；消融显示「生物响应约束」贡献 > 通用任务 loss。

## Gate 3 — 物理压实到底省不省？

**待 Gate 2 过线后启动。** 实现：head / FFN channel 物理重建（非 mask）+ 优化器状态重映射 + 继续训练。
**指标**：wall-clock、GPU-hours、peak memory、吞吐、FLOPs —— **必须含 gate/compaction/remap/恢复 的开销**。
**过线**：端到端成本确实下降（不能只测推理）。

---

## 机制 gap 判定标准（对"绝对 novelty"的诚实界定）

- 若 Gate 1 过 + Gate 2 过 + Gate 3 过：机制 gap 坐实 → 可提出「以扰动响应保真度作为结构压缩约束」的方法级 novelty（仍需覆盖边界声明）。
- 任一 Gate 不过：**机制 gap 不成立**，只能退到评测/负结果/方法观察类论文，不能宣称 novelty。


---

## 状态更新（2026-12-20）
- **Gate 1：FAIL**（Geneformer-V2-104M gene-token embedding → Ridge 探针；PCC 0.5285 vs baseline 0.5278，perm p=0.685，判别力=随机 0.0495）。详见 BioRSC_Gate1_结果.md。
- 按协议：Gate 1 未过 → 不进入 Gate 2/3 → 机制 gap 未坐实，不可宣称绝对 novelty。

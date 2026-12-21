# BioRSC Step B — 信息存在性测试（scFoundation cell embedding）

**问题**：scFM 的表示里到底有没有"扰动特异信号"？(此前三次 Gate 1 都在测"预测 Δ"，连续 FAIL。)
**日期**：2026-12-21

## 设置
- 数据：Norman 2019（GSE133344）
- 抽细胞：105 个单基因扰动 × 30 cells = 3,150 + 500 control = **3,650 cells**
- 表示：scFoundation **cell embedding 3072 维**（`OS_scRNA_gene_index.19264.tsv` 对齐 18,114/33,694 基因；token_emb+pos_emb → encoder → 4 段 pooling）
- 探针：StandardScaler → PCA 256 → 余弦
  - 5 折分层 CV（按 cell）
  - 最近质心分类（105 类）
  - 1-NN 余弦
  - 置换标签对照
  - ctrl-vs-pert 二分类（sanity）

## 结果

| 测试 | 准确率 | 说明 |
|---|---|---|
| **扰动身份分类 · 最近质心（105 类）** | **0.0889** | chance = 1/105 = **0.0095** → **9.3× chance** |
| 扰动身份分类 · 1-NN 余弦 | 0.0676 | 7.1× chance |
| 置换标签对照 | 0.0079 | ≈ chance ✔（无泄漏） |
| control vs perturbed 二分类 | 0.8356 | 表示能区分"有没有被扰动" |

## 判定：**表示里存在扰动特异信号（弱，但显著）**

- 与之前"预测 Δ"探针的 FAIL 不同：**embedding 空间可解码 perturbation 身份**（9.3× chance）→ 说明 scFM 表示确实携带扰动响应信息。
- 但这是"信息存在"（same-class seen during CV），**不等于**能泛化到 held-out 扰动（预测未见过扰动仍是另一回事，之前三次 Gate 1 已验证不行）。
- → **BioRSC 的"响应保真度约束"应该建在表示级（可测的扰动结构保持），不是"预测 Δ"**。

## 下一步（按推荐路线）
1. **结构消融前哨**：对 scFoundation 做随机 head / FFN-channel 消融，看在上述扰动可分性指标上掉多少 → 判断"结构约束"有没有可操作空间。
2. 若敏感性够：定义 BioRSC 约束 = 剪枝后保持 (a) perturbation 质心几何 (b) control-vs-pert 可分性 (c) 稀有扰动/细胞群 → 进 Gate 2（vs GASP / 通用 aux-loss / 等算力）。
3. 全程预注册 + 置换/CI/独立评审（真创新点验证协议）。

## 产物
- `~/bior/work/stepB_scf_embeddings.npz`（3650×3072）
- `~/bior/work/stepB_result.json`
- 脚本：`stepB_info_existence.py`, `stepB_probe_fast.py`

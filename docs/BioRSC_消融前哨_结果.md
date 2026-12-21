# BioRSC 结构消融前哨 — scFoundation

**目的**：Step B 已证明 scFoundation cell embedding 有扰动特异信号（105 类质心分类 0.0889 vs chance 0.0095，9.3×）。本步问：
**这个信号对结构移除敏感吗？** 若不敏感，BioRSC 的"生物约束剪枝"就没有可操作空间。

## 设置
- 子集：105 个单基因扰动 × 10 cells = 1,050 + 200 control = **1,250 cells**（`rand state 7`）
- 模型：scFoundation（12 层 TransformerEncoderLayer，144 个 attention head / 36,864 个 FFN channel）
- 消融方式：**置零**权重（head: in_proj Q/K/V 行 + out_proj 列；FFN: linear1 行 + linear2 列），**非物理移除**
- 每个条件重新 embedding 这 1,250 个 cell → StandardScaler + PCA 256 → 余弦质心 5 折分层 CV 准确率
- 随机选择（seed 123）与幅度选择（按 ||W||² 取最小 20%）

## 结果（质心分类准确率，chance = 1/105 = 0.0095）

| 条件 | 准确率 | 相对 base |
|---|---|---|
| **base（不动）** | **0.0629** | — |
| rand_head_10 | 0.0790 | +26% |
| rand_head_20 | **0.0838** | **+33%** |
| rand_head_30 | 0.0771 | +23% |
| rand_ffn_10 | 0.0629 | 0% |
| rand_ffn_20 | 0.0676 | +8% |
| rand_ffn_30 | 0.0752 | +20% |
| mag_head_20 | 0.0724 | +15% |
| mag_ffn_20 | 0.0676 | +8% |

## 判读：**没有观察到敏感性（反而略升）→ BioRSC 的"结构约束"在此指标上无操作空间**

- 随机置零 10–30% 的 head / FFN channel **没有让扰动可分性下降**（全部 ≥ base）。
- 幅度剪 20% 同样不降。
- 说明当前这个 scale 的扰动可分性信号：**对结构消融不敏感（鲁棒/弥散，或指标噪声主导）**。
- ⚠️ 不能忽略的噪声可能：子集只有 10 cells/class（5 折每折测试 2 cells/class，accuracy 噪声大）；置零 ≠ 物理移除；PCA 每次重拟合。
- 但 3 个强度、2 个目标、2 种选择方式（random/magnitude）都无下降趋势 → 即使加样本，**"保护扰动可分性 → 剪枝更好"这个机制故事也很难立住**。

## 结论（按真创新点验证协议）

1. **Step B 的"信号"不等于"可保护的结构资源"**——它对移除不敏感。
2. **BioRSC 机制 gap 仍未坐实**：先是"预测 Δ"三次 FAIL，现在"表示级约束"也看不到结构敏感性。
3. 下一步可选（需先做便宜排查）：
   - a) 排查 batch 混杂：perturbation 身份分类在**同一 gemgroup 内**是否还成立（若信号来自批效应 → 彻底否掉）；
   - b) 加大样本（30 cells/class = 3,150 cells，单条件 ~250 s）+ bootstrap CI，确认"无敏感性"不是噪声；
   - c) 换任务/换指标（例如 GSE131907 的细胞类型/稀有群，或 perturbed vs control 的 embedding 位移），找一个真的对结构敏感的行为指标再谈约束。
4. 若 a/b 确认无敏感性 → **BioRSC 作为"生物约束剪枝"的 thesis 应停**，转诊断/评测类：例如"scFM 的扰动信息对结构消融不敏感 —— 这对剪枝意味着什么"。

## 产物
- `~/bior/work/ablation_result.json`、`ablation_base_emb.npz`
- `~/bior/work/ablation_scf.py`、日志 `~/bior/logs/ablation_scf.log`

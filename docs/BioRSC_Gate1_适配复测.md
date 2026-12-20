# BioRSC Gate 1 复测（更强适配：条件化扰动头，PertAdapt 风格）— 2026-12-20

**背景**：第一次 Gate 1（Geneformer gene-token embedding → Ridge）FAIL。
本条按用户指示「给 backbone 一次更强适配机会（条件化扰动头，PertAdapt/GEARS 风格）再判 Gate 1」。

## 实现

- 数据：同一套 Norman 2019（GSE133344）105 个单基因扰动 → 映射进 Geneformer 词典后 **101 个**；Δ 矩阵 101×33,694（log1p 1e4 归一化后，扰动组均值 − 对照均值）
- 上下文表示：从 11,855 个 NegCtrl 里抽 **2,000 个**，按 Geneformer tokenizer 逻辑 tokenize（value=count/median，取 top 512 + `<cls>`）→ Geneformer-V2-104M 前向取 **CLS 768 维**
- 扰动条件：被扰动基因的 token embedding（768 维，来自同一模型的 word_embeddings）
- Adapter（PertAdapt 风格，简化版）：
  - `z = LN(CLS) + LN(e_gene)` （行级相加，PertAdapt 的 `F(x_c)+1 p(c)^T`）
  - MLP: 768 → 1024 → 1024 → 33,694（GELU, dropout 0.2）
  - 损失：**adaptive loss** = 0.5·MSE(全部 33,694 基因) + 0.5·MSE(top-20 |Δ| DE 基因)
  - 优化：AdamW lr 1e-3, wd 1e-2，300 epoch；每个扰动随机抽 control CLS 作上下文
  - 5 折按扰动划分（与 Ridge 探针同折随机种子 = 1），每折保存验证集 PCC 最优权重
  - 未实现：GO-similarity 掩码的多头注意（Geneformer 无全基因谱上下文表示，改用 768 维 CLS + 扰动 embedding 拼接/相加）

## 结果（5 折汇总，101 个扰动）

| 指标 | 条件化 Adapter | Ridge 探针(α=1e4) | train-mean 基线 | no-change |
|---|---|---|---|---|
| 逐扰动 PCC | **0.3945** | 0.5285 | **0.5278** | — |
| top-50 重叠 | **0.2556** | 0.3376 | **0.3390** | — |
| 去中心化 PCC（扰动特异成分） | **−0.0288** | ~0.0085 | 0（无扰动特异信号） | — |
| MSE（原尺度） | **0.000833** | 0.000545 | 0.0005465 | **0.000774** |
| 判别力 top-1（全 101 上，随机=1/101） | **0.0099** = 随机 | 0.0495（5折内=随机） | — | — |

逐折 PCC：0.400 / 0.414 / 0.338 / 0.376 / 0.445（都低于或接近 mean baseline 0.528）

## 判定：Gate 1 **仍然 FAIL**

按事前过线标准（PCC 显著高于 train-mean + 置换检验 p<0.05 + MSE<no-change + top-50 重叠>基线）：
- PCC 0.3945 < 0.5278（比基线和 Ridge 探针都差）
- top-50 重叠 0.2556 < 0.3390
- MSE 0.000833 > no-change 0.000774（比 no-change 还差）
- 去中心化 PCC 为负（−0.029），判别力 = 随机

→ **两次 Gate 1（线性探针 + 条件化 Adapter）都 FAIL —— 按协议不进入 Gate 2/3；机制 gap 无法坐实，不能推导出绝对 novelty。**

## 局限（诚实）
- 这是「PertAdapt 风格」的简化版（CLS 上下文 + 扰动 gene token 相加 → MLP），没有实现 GO 掩码多头注意，也没用 Geneformer 的 full gene-spectrum 表示（PertAdapt 原文用 scFoundation/AIDO.Cell 才能做全基因谱适配）。
- 每折 80 个扰动训练、33,694 维输出，样本数远小于输出维，过拟合明显（PCC 反而不如简单 Ridge）。
- 只用了 Norman 一个数据集（K562 CRISPRa）。

## 可以做的（若要继续）
1. 用全基因谱输出的 backbone（scFoundation / AIDO.Cell）做真正的 PertAdapt 复现（需要下载 checkpoint）。
2. 缩小输出到「扰动敏感基因子集」训练（top-500 DE 基因），降低过拟合。
3. 接受两次 Gate 1 FAIL：按协议停 BioRSC，转评测/诊断型论文或换题。

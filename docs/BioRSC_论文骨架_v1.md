# 论文骨架 v1（draft，待 Devil's Advocate 评审后修订）

**工作标题**：Weight-ablation sensitivity of perturbation information in single-cell foundation models is model-dependent
**中文**：单细胞基础模型中扰动信息的权重消融敏感性是模型依赖的
**措辞纪律（评审后锁定）**：全文用 "weight-ablation sensitivity / structural removal sensitivity"，**不用 "compression"**（置零≠物理移除，无延迟/显存实测）。
**目标 venue（评审判决）**：workshop 过（补实验 1 后）；bioRxiv 边缘（需实验 1–4 + 物理移除锚点）；顶会不过。

---

## Abstract（要点，~200 词）
- 痛点：scFM 部署需要压缩，但"压缩会损失哪些生物信息"缺乏 perturbation-level 的实测。
- 方法：扰动可分性探针（105 类单基因扰动，Norman 2019）+ 结构权重移除扫描（head/FFN × 50/70/90% × 随机/幅度）× 两个 backbone（scFoundation、Geneformer V2-104M）。
- 结果：原始表达本身的扰动可分信号高于两个 FM（0.166 vs 0.089/0.067）——FM 表示已有损；在 FM 内部，scFoundation 对 ≤70% 结构移除稳健（相对自身 base 保留 ≥85%），Geneformer 在 ≥90% head 移除下稳定损失 ~1/3（50% 条件跨种子符号翻转，已收窄）。
- 结论：结构消融敏感性不可跨模型外推；给出逐模型实测协议；扰动信息的"存在性"问题另文（负结果链）。

## 1. Introduction（四段式）
1. scFM 规模与部署成本 → 压缩需求（引 scPACK/MicroSC/量化工作）。
2. 现有压缩评测只覆盖 cell-type/integration 指标；扰动响应信息是否可压缩未知（引 PertEval-scFM、PertAdapt 的阴性结果）。
3. 解释性工作（Kendiukhov 系列）显示单模型冗余，但未做结构移除率 × 任务 × 跨模型对照。
4. 贡献：(i) 首个 perturbation-level 压缩鲁棒性协议；(ii) 两模型对照证明冗余度模型依赖；(iii) 压缩预算外推风险的量化证据。

## 2. Related Work
- scFM 压缩：scPACK（ICLR withdrawn）、MicroSC、scREBOUND、Geneformer 量化（Chen 2026 Nat Comput Sci）——均评 cell-type/整合指标。
- scFM 解释/冗余：Kendiukhov 2603.11940（SAE 特征消融、分化控制、单模型）、2602.17532（attention ≠ 调控信号）、Intermediate Layers（2604.14838）。
- 扰动预测基准：PertEval-scFM、scPerturBench、PertAdapt（scFM 预测 held-out Δ 失败）——我们的负结果链与之呼应。
- delta 声明：指标（扰动可分性）× 干预（结构移除率）× 对照（跨模型）三轴组合未见。

## 3. Methods
3.1 数据：Norman 2019（GSE133344，105 单基因扰动，3,650 cells 子集）；GSE131907（LUAD，7 refined 类型 × 250 cells，样本分组）。
3.2 模型：scFoundation（119M，12×768×12，19,264 基因）；Geneformer V2-104M（BertForMaskedLM，rank-tokenize，CLS/EOS）。
3.3 探针：StandardScaler → PCA 256 → 余弦质心分类；5 折（细胞类型用 StratifiedGroupKFold by Sample）；500× class-level bootstrap CI。
3.4 压缩协议：权重置零（head: Q/K/V 行 + out 列；FFN: fc1 行 + fc2 列）；随机（seed 123/456/789）与幅度（‖W‖² 最小 k）；10 条件 + base。
3.5 对照：置换标签 ≈ chance；gemgroup 中心化（批排除）；多种子复核。
3.6 局限（预注册已列）：置零≠物理移除；线性弱探针；单数据集/任务/2 模型。

## 4. Results
4.1 scFoundation：扰动可分性 base 0.0889（9.3× chance）；≤70% 移除 Δ≤0.012；90%/幅度移除 −0.008~−0.027（表 1 + 图 1 曲线）。
4.2 细胞类型：base 0.969；≤70% Δ≤0.005；90% −0.041~−0.066（种子复现）（表 2 + 图 2）。
4.3 Geneformer：base 0.0667（7.0× chance）；**≥90% head 移除稳定损失 ~1/3**（3 种子 −0.022~−0.027）；50% 条件跨种子符号翻转（−0.033/+0.011）→ 种子扩展（exp1）裁决（表 3 + 图 3 两模型对照）。
4.4 无 FM 基线：原始表达质心 0.1663 > scF 0.0889 > GF 0.0667；strong-20 子集 0.45 vs 0.295/0.225 → FM 表示在扰动维度有损（图 5）。
4.5 任务×模型交互：保留率排序（图 4 热力图：模型 × 任务 × 移除率）；GF 细胞类型臂（exp3b）补任务轴。
4.6 负结果链（附录）：held-out Δ 预测三次 FAIL + FM 表示有损 → "可解码≠可预测≠表达保留"。

## 5. Discussion
- 为什么模型依赖：训练目标/语料/架构差异（Geneformer rank-token + 细胞级对比 vs scFoundation 全基因谱 MAE）——机制假设，标注为推测。
- 实践含义：压缩预算逐模型实测；scFoundation 可激进压缩（≥70%）而 Geneformer 不宜。
- 与"生物约束剪枝"负结果的关系：扰动信息弥散 → 无局部可保护资源 → 约束式剪枝无操作空间（引 BioRSC 阶段文档）。
- 局限与未来：物理移除+重训练验证、第三模型（UCE/Tahoe-X1）、第二数据集（GSE161824 KRAS）、量化维度。

## 6. 图表清单
- 图 1：scFoundation 扰动/细胞类型保留率曲线（随机 vs 幅度）。
- 图 2：GSE131907 细胞类型压缩曲线 + 种子复核。
- 图 3：两模型扰动保留率对照（主图）。
- 图 4：模型 × 任务 × 移除率保留率热力图。
- 表 1–3：全条件数字（已有 JSON）。
- 附录 A：负结果链（Δ 预测三败）。

## 7. 待办（评审后）
- [ ] Devil's Advocate 评审意见吸收
- [ ] gf_seed 复核结果填入 4.3
- [ ] 覆盖边界声明（Scopus/WoS/CNKI 不可达）写入 Methods 或附录
- [ ] 引用逐条 reference_verify

# 论文骨架 · Weight-Ablation Sensitivity of Biological Information in Single-Cell Foundation Models

**目标 venue**（评审 v2 判定）：bioRxiv 预印本 → Bioinformatics (original/benchmark) 或 Oxford ICO；Genome Biology 不建议（线性探针给不了机制洞察）；ML workshop 为保底。
**主张边界**（v6 冻结，评审 A1/A2 约束）：
- 不说 "first"（Kendiukhov BMC Genomics 2026 已做 scGPT+GF head 消融）；
- 不说 "scFM 普遍弥散"（普适表述已收回）；
- 主张 = "消融敏感性剖面在被考察的模型–任务对上不同；逐模型实测必要"；
- 全文用 "weight-ablation sensitivity"，不用 "compression"（置零≠物理移除）。

---

## 1. Abstract（四句结构）
1. 背景：scFM 部署增长，压缩/剪枝预算缺乏任务级依据。
2. 方法：预注册的 head/FFN 结构化置零扫描（随机+幅度 × 50/70/90%），两个模型（scFoundation 119M、Geneformer V2-104M）× 两类任务（105 类扰动可分性、7 类细胞类型）× 两个扰动数据集（Norman GSE133344、GSE161824 KRAS Perturb-seq）。
3. 结果：scFoundation 两类信号在 ≤70% 移除下保留 ≥85%；Geneformer 在 ≥90% head 移除下稳定损失 ~1/3 扰动信号（10 种子），细胞类型任务 50% head 移除即降 0.13 绝对准确率；原始表达基线（0.166）高于两个 FM（0.089/0.067）。
4. 结论：消融敏感性是模型特异的，不能跨模型外推；FM 表示本身在扰动身份维度上相对表达空间有损。

## 2. Introduction（四段式）
- **痛点**：scFM（scFoundation/Geneformer/scGPT/UCE）参数量大、部署成本高；剪枝/压缩实践缺乏"哪些生物信息在哪些结构单元上"的证据。
- **不足（正面引撞车）**：现有 scFM 压缩工作（scPACK/MicroSC/量化）只评 cell-type/integration 指标；Kendiukhov 2026（BMC Genomics, 10.1186/s12864-026-12965-8）已证明 head 消融在扰动靶预测上无降级（scGPT+GF V2-316M，重要性排序 head），提出 distributed redundancy——但**未覆盖 scFoundation、FFN 通道、随机 vs 幅度选择器、量化保留曲线、细胞类型轴**。
- **洞察**：消融敏感性必须按 (模型 × 任务) 实测；且须以"无 FM 基线"为参照系，否则高估 FM 表示价值。
- **贡献**（三条，措辞匹配证据）：① 结构化移除扫描协议 + 两模型两任务两数据集对照；② 模型依赖的敏感性剖面（scF 弥散 / GF head 敏感，两轴一致）；③ 负结果链：FM 表示在扰动身份维度有损（原始表达 > FM）+ 原"生物约束剪枝"thesis 证伪。

## 3. Related Work（四小节）
1. scFM 压缩与量化（scPACK、MicroSC、scREBOUND、AuditCell niche——时间窗口收窄的诚实标注）。
2. scFM 可解释性与消融（Kendiukhov 三篇：BMC Genomics head 消融 / 2603.11940 massive redundancy / 2603.01752 SAE 跨模型；s41598-026-82660-x SAE 因果消融；2610.00373 置零消融方法学——limitations 正面回应）。
3. NLP/ViT head 与 FFN 剪枝先例（Michel et al. 2019 类；mag>random 是已知现象，本文不声称新发现；LoRAP/CAHP/RAPID 引为方法论移植来源）。
4. scFM 评测敏感性（10.1002/advs.79375；2602.16696 simple models outperform；2612.04139 Zo-1 闭式算子——负结果链第三方佐证）。

## 4. Methods
- 模型与加载（scFoundation 119.25M cell embedding 3072-d；Geneformer V2-104M mean-pooled last_hidden_state）。
- 数据集（Norman 3,650 cells / GSE131907 1,750 cells / GSE161824 2,940 cells；抽样与防泄漏协议）。
- 消融条件表（rand/mag × head 50/70/90 × ffn 50/70/90；选择规则：||W||² 最小；种子 123 + 复核）。
- 探针（StandardScaler→PCA-256→余弦质心；5 折分层/分组 CV；500× class bootstrap CI；logistic 强探针对照）。
- 预注册与偏差日志（v1→v6 全部转向诚实记录：H1/H2 判定、exp1 scf 臂 bug、"first" 收回、主张降级）。

## 5. Results
- **5.1 scFoundation 扰动轴**：base 0.0899（7 种子 σ=0.0038，9.4× chance）；弱探针（质心）head_50/70 Δ=+0.0185/+0.0188（7/7 正）——**exp1d 裁决为弱探针伪影**（强 logistic 探针同批嵌入：head_50/70/90 Δ=−0.008/−0.018/−0.024，单调温和代价；mag_ffn_70 −0.043）；强探针下弥散性仍成立（50% 移除仅损失信号 ~5%，90% ~14%）；mag_ffn_70 弱探针 Δ≈−0.0135（7/7 负，跨 4 种子集一致）。双探针方向相反如实双报（回应评审 A4）。
- **5.2 scFoundation 细胞类型轴**：base 0.9691；≤70% Δ≤0.005；90% head −0.049~−0.066 / FFN −0.038~−0.043（种子确证）；保留率 92–95%。
- **5.3 Geneformer 双轴**：扰动轴 base 0.0667；head_90 Δ −0.018~−0.034（10 种子全负，均值 −0.024）；head_50/70 弱负向（均值 −0.016/−0.017，噪声带边缘，不作强主张）；mag_head 保留 81–88%。细胞类型轴：head_50 −0.131、head_90 −0.185（quick arm，趋势级）。
- **5.4 无 FM 基线**：原始表达 SVD-256 质心 0.1663 > scF 0.0889 > GF 0.0667；logistic 强探针同序（scF 0.179 / GF 0.090）；strong-20 子集 0.45/0.295/0.225 → FM 表示在扰动身份维度有损。
- **5.5 第二扰动数据集（GSE161824 KRAS）**：两模型 2.0–2.3× chance（地板）；消融效应被噪声淹没 → 边界条件记录，不并入主结论。
- **5.6 种子稳健性汇总**：scF 扰动轴 10 选择种子（123/456/789 + 101–707）：head_50/70 正向提升 9/10 种子（均值 +0.014/+0.018），head_90 无代价（均值 −0.0008）；GF 扰动轴 10 种子：head_90 全负（均值 −0.024），head_50/70 弱负向（均值 −0.016/−0.017，噪声带边缘）；细胞类型轴 90% 代价跨种子确证（scF head −0.049~−0.066 / FFN −0.038~−0.043）。异常值处置：seed 123 "+0.03 异常"先判噪声、后被 exp1b 推翻为均值层面真实（诚实记录两次判断）；GF head_50 单种子符号翻转 → 均值层面弱负。

## 6. Discussion
- 模型依赖的敏感性剖面：两任务轴上 GF 均比 scF 敏感 → 剖面一致，但 n=2 模型下因素混淆（模型/任务/数据集/分词），归因留待第三模型复制。
- 压缩实践含义：预算不能跨模型外推；"≥70% 移除安全"只对 scF 且只对线性探针可读出的信号成立。
- 负结果链：BioRSC「生物约束剪枝」证伪（无结构资源可约束）→ FM 表示有损（相对表达）→ mag head 可保留 ≠ 生物约束（评审 A6：magnitude-selectable 与 biologically constrained 分离论证）。
- 局限（全列）：置零≠移除（无重训练修复）；线性弱探针（logistic 对照已做）；单任务每数据集；输入约定偏离官方管线（两模型，limitations 标注）；Scopus/WoS/CNKI/GS 不可达（覆盖边界声明）；exp4 无判别力；exp3b 无种子复核。

## 7. Data / Code Availability
- 代码：github BioRSC repo（scripts/ + gates/ 全部结果 JSON + docs/ 预注册 v6）。
- 数据：GSE133344 / GSE131907 / GSE161824（GEO 公开）；模型 checkpoint 公开（scFoundation HuggingFace、Geneformer HuggingFace）。

---

## 图清单（候选，程序化生成，绝不 AI 生图）
- Fig 1：协议示意（模型 × 任务 × 移除条件矩阵）。
- Fig 2：scF 双轴保留曲线（扰动 + 细胞类型，误差棒 = bootstrap CI）。
- Fig 3：GF 双轴（扰动 10 种子点分布 + 细胞类型 head_50/90）。
- Fig 4：无 FM 基线对照条形图（原始表达 vs 两 FM，centroid + logistic + strong-20）。
- （备选）Fig 5：GSE161824 地板效应。

## 待办依赖
- exp1b（scF 7 种子修复版）→ 补 5.6 scF 种子汇总；
- 评审 v2 的两个强制改写已落入 v6 文档（本骨架遵循）；
- 第三模型（scGPT/UCE）为"最强升级实验"（评审指定），可选。
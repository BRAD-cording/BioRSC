# BioRSC 文献综述（归集版）· Gap 交叉验证终稿

**日期**：2026-12-20
**被检验的 gap（原文 §3 收窄版）**：
> 用**实验测得的、细胞上下文特异的扰动响应保真度**约束**继续训练期间移除哪些内部 Transformer 结构（attention head / FFN channel）**，并在中间阶段**物理压实**、计入**完整训练成本**。

**一句话结论**：
**Gap 作为"交集"是真实的（可达源中未检出直接撞车），但它是组合式空白，不是机制空白** —— 每个零件都有前作（FASP 约束 head 剪枝、TAP-Path 任务自适应物理移除、GASP 物理重建、CAP 因果归因剪枝、scPACK/MicroSC/scREBOUND/Geneformer 量化等）。它的"真"取决于两件事：① 覆盖边界之外的撞车（Scopus/WoS 未覆盖）；② Gate 1 前提（scFM 是否真能预测扰动响应）。**novelty = provisional（warn）**。

---

## 1. 归集方法

- **检索轮次**：3 轮（2026-12-20）
  - R1（`paper_search` 多源）：14 条 query × 默认源（OpenAlex/Crossref/PMID/EPMC/arXiv/DOAJ/DBLP+S2）
  - R2（浏览器/Exa）；OpenReview 搜索、IA Scholar（scholar.archive.org）、Exa `site:ieeexplore.ieee.org` / `site:dl.acm.org`
  - R3（浏览器）：Google Scholar 2 条 query（10 条/页）、Semantic Scholar 网站（360 results）
- **来源覆盖**：OpenAlex ✅、Crossref ✅、PubMed ✅、Europe PMC ✅、arXiv ✅、DOAJ ✅、GitHub ✅、OpenReview ✅、IA Scholar ✅、Google Scholar ✅、Semantic Scholar(网站) ✅、IEEE Xplore ⚠️(经 Exa site:)；**未覆盖**：Scopus、Web of Science、CNKI、DBLP、IEEE/ACM 直连
- **去重后核心语料**：约 45 篇（下面按簇列 39 个条目）

---

## 2. 语料总表（按簇）

### A. 单细胞基础模型（scFM）的效率 / 压缩

| 文献 | 方法 | 与 BioRSC 的关系 |
|---|---|---|
| Chen et al. 2026, Nat Comput Sci, 10.1038/s43588-026-00972-4 | Geneformer 系列 scaling law；**4-bit 量化 + QLoRA**；同 batch 微调时间 15% / 显存 34%；保嵌入空间 | 量化/QLoRA 是必需基线，不是结构剪枝 |
| scREBOUND (Zhang 等, OpenReview uA8BcIuZc4, ICLR 2026 投稿) | 生物先导 compression 减 input token；batch encoding；multi-granular 对比损失；17× 推理 / 30× 内存 | token 级压缩已占；非结构单元 |
| ATSFormer (Gao 等 2026, Bioinformatics, btag621) | 注意力引导无参 Adaptive Token Sampling（基因组序列） | 生物 token 剪枝在邻近域已有 |
| Xpressor (Kalfon 等 2026, ML:Health, aea764) | cross-attention 跨生物尺度压缩（gene→cell） | 隐表征压缩已有 |
| RegFormer (Hu 等 2026, Nat Commun, 72198-x) | GRN 引导 Mamba 基础模型（25M cells） | 生物先验架构已有 |
| MicroSC (Denvis 2026, SSRN 7142698) | 51M scGPT 蒸馏 → 1.5–7.7M；38 GPU-h | 模型级压缩（蒸馏）已有 |
| **scPACK** (Liu 等, ICLR 2027 投稿/第三方标注 withdrawn, potentialpaper 52332) | gene embedding=sparse dictionary atoms；**width+depth 压缩**+teacher matching+Nash weighting；3.74M 学生、7.29% 参数、2.86× 吞吐 | **scFM 结构压缩（width/depth）+蒸馏已有前作** |
| AdaGeneBudget (Kim & Hwang 2026) | cell-adaptive gene-token 预算（训练无关） | 输入层自适应预算已有 |
| *Rethinking One Gene, One Token* (Xiong 等 2026, arXiv:2611.05410) | transcriptome-aware tokenization | token 冗余已有认识 |
| BioMod (Meng 等 2026, bioRxiv 2026.10.12.758490) | 生物模块 tokenization | 同上 |
| GERM (ICML 2025, OpenReview oyUiJmkD7H) | Outlier removal 促低秩适应（基因组 FM） | 邻近域 |
| Maleki 等 (OpenReview tKn6gpvlUX, ICLR 2025 投稿) | drug-conditional adapter，高效微调 scFM 做零样本分子扰动预测 | 高效微调+扰动预测已有 |
| xTrimoGene (NeurIPS 2023, OpenReview gdwcoBCMVi) | 高效可扩展 scRNA-seq 表征学习 | 早期效率工作 |
| CellxPert (arXiv 2605.00930; OpenReview gfamCTnXMg, ICLR 2026 withdrawn) | 多模态 scFM + 推理期 MCMC steering | 扰动建模、非压缩 |

### B. 通用结构化剪枝 / 任务与群体约束

| 文献 | 方法 | 关系 |
|---|---|---|
| GASP (Chahbouni 等 2026, Computers 15100679) | adaptation-preserving；warm-up+渐进稀疏+温度退火；**Otsu 阈值+物理重建**（CNN 通道/Swin MLP 单元） | **物理紧凑重建已有**；与生物/单细胞无关 |
| GASP (Palma 等 2026, arXiv:2612.06744) | group-sparse 正则 + 动态强度（语言/视觉） | 同名异文；通用正则 |
| RIFP (Shi 等 2026, KBS 115687) | 信息流稳定性 + 自适应剪枝预算 | 稳定性感知剪枝已有（无摘要可读） |
| FASP (Zayed 等 2024, AAAI, 10.1609/aaai.v38i20.30256) | 剪 attention head 时同时看**公平性**与性能（无需重训） | **“群体指标约束 head 剪枝”最像** |
| LLM-Pruner (Ma 等 2023, arXiv:2305.11627) | 结构化剪枝 LLM 基线 | 通用 |
| **TAP-Path** (Hasan 等 2026, arXiv:2609.04071) | 病理 FM：task-adaptive block 选择+**物理移除 block**+patch-token 剪枝+**validation-only rare-aware** 目标 | **最像的“任务自适应物理剪枝+稀有类”** |
| CAP (arXiv:2606.19350) | 因果归因剪 head 保推理 | “用能力指标约束 head 剪枝”已有 LLM 先例 |
| HEADS (IEEE 11173124) / Pruning by Block Benefit (IEEE 11375644) / Task-aware SP for ViT (IEEE 11771938) | head-wise sparsification / block benefit / task-aware ViT pruning | task-aware pruning 家族 |
| Structured Directional Pruning via **Perturbation** Orthogonal Projection (IEEE 10757364) | 数学“扰动”正交投影 | 同名误导，非生物扰动 |
| TAPIOCA (arXiv:2605.14738) | 任务感知剪枝为何提升 OOD | 理论 |
| Pruning NN models for gene regulatory dynamics (NeurIPS 2024, ACM 3737916.3741648) | 数据+领域知识剪枝 GRN 模型 | 生物域剪枝已有，但对象是 GRN 模型非 scFM |

### C. 扰动预测与评测（BioRSC 的度量基础）

| 文献 | 要点 |
|---|---|
| Wei 等 2025, Nat Methods, 10.1038/s41592-025-02980-0 | **scPerturBench**：27 方法 × 29 数据集 × 6 指标 |
| PertEval-scFM (Wenteler 等 2024, bioRxiv 202410.02.616248; ICML'25) | **scFM embedding 对扰动预测未稳定优于基线** |
| Li 等 2026, Sci Adv, aed3414 | 13 方法系统比较 |
| PertAdapt (Bai 等 2025, bioRxiv) | 条件敏感适配 scFM 做扰动预测 |
| *Simple models outperform scFMs* (arXiv:2602.16696) | 对 scFM 价值的强质疑 |
| *Where single-cell foundation models help* (bioRxiv 2026.11.03.763968) | 5 个 FM 基准 |
| PerturBench (ACM 10.52202/085713-3225) | benchmark |
| scREPA (Comput Biol Chem 2025, 108712) | 循环一致表征对齐预测扰动响应 |
| Beyond the Final Layer (bioRxiv 2026.10.05.756880) | 中间层探针优于末层 |
| PopFloor (arXiv:2612.25764) | 有限样本 Wasserstein 偏低 |
| *Towards Principled Evaluation…* (bioRxiv 2026.07.23.740433) / *leakage-aware benchmark* (2026) | 评测规范/泄漏 |
| CytoWave (arXiv:2611.02311) | 扰动中心化预训练 |
| Kedniukhov 等 (10.21203/rs.3.rs-9082476/v1) | scFM interpretability：attention 更像共表达，不是独特调控信号 |

---

## 3. 综述（按论点组织）

### 3.1 scFM 压缩已进入"百花齐放"阶段，但都走 token/量化/蒸馏/架构路线
从 Geneformer 量化（Chen 2026）、token 压缩（scREBOUND、ATSFormer、AdaGeneBudget、Xpressor、Rethinking One Gene One Token、BioMod）到蒸馏（MicroSC、scPACK），**"让 scFM 变小/变快"这件事本身已经没有空白**。scPACK 已经把 width+depth 级结构压缩 + 蒸馏做出来了 → 任何"结构压缩 scFM"的宽泛主张都被堵死。

### 3.2 结构化剪枝的通用零件已经齐了（含物理重建、任务自适应、群体约束）
- 物理重建：GASP(Computers) Otsu + 结构重建；TAP-Path 直接移除 block 并重训
- 任务/能力自适应：TAP-Path（task-adaptive）、CAP（因果归因）、TAPIOCA、task-aware ViT pruning
- 群体约束：FASP（head + fairness）、TAP-Path（rare-aware）
→ 所以 **"adaptive pruning"、"physical compaction"、"rare-group protection" 都不能当独立新颖点**（与原文 §2 一致）。

### 3.3 扰动预测评测已成熟，且给出一个硬警告
scPerturBench（27×29×6）与 PertEval-scFM 给出了完整评测体系，但二者都指出：**scFM 的扰动预测能力并未稳定优于简单基线**，且评测本身有偏差（PopFloor）。→ BioRSC 想用"扰动响应保真度"当约束，前提是该 backbone 真的能预测扰动（否则约束的是噪声）。

### 3.4 那 gap 到底还剩什么？
把上述三条放进同一张图，唯一没被占的位置是：
**用实验测得的、细胞上下文特异的扰动响应保真度（+稀有细胞群风险）当作结构剪枝的"生物功能约束"，在 scFM 上做 head/FFN-channel 级剪枝 + 中间物理压实 + 端到端成本核算。**
—— 这是一个**组合式 gap**（每个零件都有先例，只缺这个组合与约束信号本身）。

---

## 4. Gap 交叉验证

### 4.1 逐组件矩阵

| 组件 | 前作（已覆盖） | 是否还开 |
|---|---|---|
| head / FFN-channel 结构剪枝 | LLM-Pruner、FASP、GASP、RIFP | 在 scFM 上：**开** |
| 物理压实/重建 | GASP(Computers)、TAP-Path | **中置（训练中期）**：**开** |
| 约束信号 = 任务/群体指标 | FASP、TAP-Path、CAP | **开**（仅“扰动响应保真度”这一信号） |
| 约束信号 = 实测扰动响应 | **未检出** | **开** |
| scFM 压缩 | 量化/蒸馏/token/width-depth（scPACK 等） | **开**（结构剪枝） |
| 成本核算（含 compaction 开销） | 无专门工作 | **开**（但不算新颖点） |

### 4.2 四个反驳测试
1. **"这不就是 task-aware pruning 吗？"** —— 部分成立。若 BioRSC 只等于"加一个任务 loss"，就是 incremental。必须证明"生物响应约束"提供了通用任务 loss 不能提供的东西（消融）。
2. **"这不就是 FASP/TAP-Path 的域迁移吗？"** —— 部分成立。不同点：FASP 是公平性（无生物），TAP-Path 是病理 block+rare-aware（无扰动响应）。
3. **"scFM 压根不会预测扰动，gap 是伪的？"** —— 最危险的质疑（PertEval-scFM）。若 Gate 1 不过，这个 gap 就变成"在一个不会做该任务的模型上做约束"。
4. **"付费库里早有人做过？"** —— 未覆盖 Scopus/WoS；只能写"在可达源未检出"。

### 4.3 判定

| 问题 | 判定 |
|---|---|
| 这个 gap 在可达文献中是否已被覆盖？ | **否**（未检出直接前作） |
| 它是"真空白"还是"组合空白"？ | **组合空白**（每个零件都有前作） |
| 它能撑一篇 PhD 的 novelty 吗？ | **有条件能**：取决于消融（vs 通用 aux-loss、vs GASP、vs FASP）与 Gate 1 |
| 现在可以写"novel"吗？ | **不能** → provisional（warn） |
| 覆盖边界之外还有风险吗？ | 有（Scopus/WoS 未覆盖，付费全文未读） |

**最终表述（建议写进论文/开题）**：
> 在 OpenAlex、Crossref、PubMed、Europe PMC、arXiv、DOAJ、OpenReview、scholar.archive.org、Google Scholar、Semantic Scholar 及 IEEE/ACM 站点限定检索中，**未检出**以实验测得扰动响应保真度约束 scFM 结构（attention head / FFN channel）剪枝并进行中间物理压实的直接前作；最相近的工作为 FASP（公平约束 head 剪枝）、TAP-Path（任务自适应物理剪枝 + rare-aware）与 GASP（自适应结构化剪枝 + 物理重建）。该方向属组合式空白，novelty 仍为 provisional。

---

## 5. 对原文档的修订建议（必改）

1. §2 加 TAP-Path（2026）与 **scPACK（ICLR 2027，withdrawn）**；把 FASP/TAP-Path 明确写为"最像的邻居"。
2. §7 参考文献：Wei et al. 补第一作者；scREBOUND 标 OpenReview/ICLR 2026 submission（非 Crossref 可核）；GASP arXiv 用 arXiv id 引用（与 Computers 版同名异文要区分）。
3. §5 数据：GSE131907 的 **处理矩阵与 raw UMI 矩阵都在 GEO FTP 公开**（原句"controlled-access"需改）；患者映射只能用 Feature_Summary.xlsx 的 Patient id（44 patients）。
4. §5 样本：GSE161824 是 A549 细胞系（KRAS 90,261 cells / TP53），GSE171145 只有 RAW.tar（9 样本）。
5. 在 §6 Go/No-Go 里加三条硬门：Gate 1 backbone 扰动预测显著优于 no-change；Gate 2 消融击败通用 aux-loss 剪枝与 GASP；Gate 3 端到端成本含 compaction 确有改善。

---

## 6. 覆盖边界（必须与结论同时出现）

- 覆盖：OpenAlex、Crossref、PubMed、Europe PMC、arXiv、DOAJ、GitHub、OpenReview、IA Scholar、Google Scholar、Semantic Scholar(网站)、IEEE/ACM via Exa site:
- **未覆盖**：Scopus、Web of Science、CNKI、DBLP、IEEE/ACM 直连（Cloudflare/418）
- 未读全文：RIFP（无摘要）、多数期刊论文只读摘要（除非开放获取）；scPACK、scREBOUND 为投稿/镜像来源
- 时间窗：到 2026-12-20
- 结论强度："未检出"≠"不存在"；判"活"= warn。

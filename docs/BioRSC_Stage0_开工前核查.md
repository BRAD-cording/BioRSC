# BioRSC Stage 0 — 开工前核查报告（2026-12-20）

> 承接《BioRSC 文献综述_覆盖度_跨检验》的 Conditional GO 裁决。Stage 0 目标：不用 GPU 把数据/backbone/环境的前提坐实，产出《pilot 设计冻结》。

## 0.1 GSE131907（LUAD 主数据）— ✅ 可用

**实测（2026-12-20，GEO FTP + eutils）：**

| 项 | 实测值 | 文档声称 | 判定 |
|---|---|---|---|
| 细胞数 | **208,506**（cell_annotation 行数） | 208,506 | ✅ |
| 样本数 | **58**（Sample 列 58 个 unique） | 58 samples | ✅ |
| 患者数 | **44**（Feature_Summary 的 `Patient id` 列：P0001…，30 人 1 样本、14 人 2 样本） | 44 patients | ✅ |
| 组织来源 | 7 类：tLung 45149 / nLung 42995 / nLN 37446 / mBrain 29060 / mLN 21479 / PE 20304 / tL/B 12073 | — | 与原文一致 |
| 细胞类型 | `Cell_type` 10 类；`Cell_type.refined` 7 类；`Cell_subtype` 49 类 | — | 有 |

**cell_annotation 列**：`Index, Barcode, Sample, Sample_Origin, Cell_type, Cell_type.refined, Cell_subtype`
（**没有显式 patient 列** → 患者必须从 Feature_Summary xlsx 的 `Patient id` 映射，或 sample 数字后缀推，后者不可靠（28 组 ≠ 44 人））

**稀有群（Cell_subtype 尾部，做 rare-group 约束用）**：Mesothelial cells 35、tS3 64、EPCs 75、pDCs 172、CD207+CD1a+ LCs 177、FB-like cells 201、GrB-secreting B cells 205、Smooth muscle cells 223、Lymphatic ECs 289、Pericytes 299、CD141+ DCs 303、Myofibroblasts 339

**可下载文件（GEO FTP，HTTP 200）**：
- `GSE131907_Lung_Cancer_cell_annotation.txt.gz` 1.8 MB（已下，验证 208,506×7）
- `GSE131907_Lung_Cancer_Feature_Summary.xlsx` 19 KB（已下，含 Patient id/Sex/Age/EGFR/Stage）
- `..._normalized_log2TPM_matrix.rds.gz` 826 MB / `.txt.gz` 2.9 GB
- `..._raw_UMI_matrix.rds.gz` 604 MB / `.txt.gz` 390 MB ← **raw UMI 矩阵公开**
- 建议用 `normalized_log2TPM_matrix.rds` 或 `raw_UMI` 两者之一；Geneformer 需 raw counts → 用 raw UMI。

**许可/DUA**：eutils efetch 记录无 DUA 文本；GEO 页面（acc.cgi）本机被 reCAPTCHA 拦截。**结论：处理矩阵与 raw UMI 均在公开 GEO FTP；未见 DUA 条款，但原始 FASTQ 是否公开未核**。使用需引用原文（Kim et al. 2020 Nat Commun）并遵守 GEO 条款。

**陷阱**：文档说"raw data are controlled-access" —— 与我们看到 FTP 公开的 raw UMI 矩阵不符，**需以原页面为准，文档该句应改**。

## 0.2 扰动响应数据（Perturb-seq）— 候选已核

| 数据集 | 可用性 | 内容 | 备注 |
|---|---|---|---|
| **GSE161824** | ✅ GEO FTP 有处理矩阵 | A549 **KRAS / TP53** 饱和变异 Perturb-seq；64 样本；KRAS processed cells **90,261**；`variants2cell.csv` 每细胞变异标签；processed mtx 778/791 MB；rawcounts 1.6 GB | 细胞系（A549）非 LUAD 组织 → 只能做 stress test，文档已这样定位 |
| **GSE133344** (Norman 2019) | ✅ 16 样本 | 基因互作组学 Perturb-seq | 经典 benchmark |
| **GSE264667** (Replogle 检索命中) | ✅ 224 样本 | Transcriptome-wide characterization of genetic perturbations | 可能是 Replogle 2022 基因组尺度 Perturb-seq |
| **scPerturBench** 数据集 | ✅ README 说明 | 27 方法 × 29 数据集，Figshare + Zenodo 打包 | 与 benchmark 对齐 |

**上下文错位提醒**：GSE161824 = A549 细胞系；GSE131907 = LUAD 患者组织。用细胞系 Perturb-seq 的响应保真度去约束患者肿瘤模型的结构，**必须单列为 stress test**（reviewer 会打）。

## 0.3 Backbone 选型 — 选 Geneformer-V2-104M

| 模型 | 可得性（2026-12-20） | 判定 |
|---|---|---|
| **Geneformer-V2-104M** | hf-mirror 可下：`Geneformer-V2-104M/model.safetensors` **398.2 MB** + config.json + generation_config.json + training_args.bin | ✅ **pilot 首选** |
| Geneformer-V1-10M / V2-316M / V2-104M_CLcancer | 同上仓库在列 | 备选 |
| scGPT (whole-human) | HF 无官方 checkpoint（hf-mirror `bowang-lab/scGPT` 404）；官方 README 指向 **Google Drive** | ❌ 该网络不可达，不选 |
| RegFormer / scFoundation | 未查 | 后续 |

**远程算力（ubuntu@223.107.73.4:2003）实测**：
- GPU：2× RTX 4090D 24 GB；**GPU1 空闲（0 MiB）**，GPU0 被现役服务占 23.7 GB
- `/home/ubuntu/venv`：Python 3.12，**torch 2.6.0+cu124，transformers 4.57.6，accelerate 1.16.0，peft 0.22.0，torchao 0.10.0**，cuda available，2 devices
- 磁盘 `/home` 318 GB 可用
- 网络：**hf-mirror 200；huggingface.co 000；github 000；pypi 的 geneformer 包 404**
  → 权重走 hf-mirror；`geneformer` 需从 Windows 主机（能访问 GitHub）拉源码后 scp 上去。

## 0.4 结构剪枝基线（mag/fisher/taylor head·FFN）— 待执行

Stage 0 的定义是「开工前核查（零 GPU）」，0.4 的"跑通基线"需要 GPU → 归入 Gate 1/2 的第一步。本节冻结设计：
- 剪枝单元：attention head（按 head 维度归零/重建）+ FFN hidden channel
- 打分：magnitude / Taylor（一阶）/ Fisher（经验 Fisher）；全局阈值剪到指定稀疏度
- 物理重建：把保留的 head/通道拼回更小的 dense 权重（不掩码）
- 重训：剪后继续训练若干步（其余训练设置与 BioRSC 完全一致）
- 复现目标：GASP(Computers) 的自适应 gate + Otsu 阈值 + 结构重建（如有开源代码）

## 0.5 《pilot 设计冻结》草案

- **Backbone**：Geneformer-V2-104M（HF transformers 兼容）
- **主数据**：GSE131907（LUAD）—— 患者级分组（44 patients），稀有群按 Cell_subtype 尾部的 12 个群
- **扰动数据**：GSE161824（A549）作 stress test；GSE264667/Norman 等作主扰动保真度数据（待 Gate 1 前再核字段）
- **切分**：患者级 / 研究级 / 扰动级，**不随机切细胞**
- **Gate 1 过线**：held-out 扰动预测显著优于 no-change 基线（DE overlap / 响应相关性 / 扰动区分度），先写死 margin
- **Gate 2 过线**：等算力下 BioRSC 击败「通用 aux-loss 剪枝同粒度」与 GASP
- **Gate 3 过线**：含 compaction + optimizer-state remap + 恢复训练的端到端成本确有改善

**下一步（Gate 1 准备）**：在远程 `~/bior` 建工作区 → 从 hf-mirror 拉 Geneformer-V2-104M → 从 Windows 传 geneformer 源码 → 跑 tokenizer + masked LM 冒烟 → 搭 held-out 扰动预测管线。


---

## 0.6 远程环境搭建 + 冒烟（2026-12-20 完成）

**远程机** ubuntu@223.107.73.4:2003，venv=/home/ubuntu/venv（torch 2.6.0+cu124，transformers 4.57.6）
新增安装：anndata 0.13.5、loompy、datasets 3.6.0、seaborn、scanpy、tdigest；huggingface_hub 固定 0.36.2（datasets 最新版要 hub>=1.0，会撞坏 transformers 4.57.6 —— 已回退）

**工作区** `/home/ubuntu/bior`
- `geneformer_hf/Geneformer-V2-104M/`：model.safetensors 417.6 MB + config + generation_config + training_args.bin（经 hf-mirror 下载；huggingface.co 从远程 000）
- `geneformer_hf/geneformer/`：官方 Geneformer 代码 + V2 词典（token_dictionary_gc104M.pkl 等，55 个文件）
- `geneformer_pkg/`：bicklab 镜像的旧版 geneformer 包（备用）

**冒烟结果（CUDA_VISIBLE_DEVICES=1）**
- 模型加载 OK：BertForMaskedLM，hidden 768，12 层，12 头，intermediate 3072，vocab **20275**，max_pos 4096，**104.39M 参数**，fp32
- 词典 **token_dictionary_gc104M.pkl = 20275**，与模型 vocab 完全对上（min 0 / max 20274；pad 0 / mask 1 / cls 2）
- gene_median_dictionary_gc104M 42005；gene_name_id_dict_gc104M 63675
- 注意：bicklab 旧包的 token_dictionary.pkl 是 25426（V1 词典）→ 用 V2 必须用 gc104M 词典

**下一步（Gate 1 准备）**
1. 拉 GSE161824 KRAS processed matrix（778 MB）+ cell metadata（34 MB）到远程 → 得到 control/perturbed + variant 标签
2. 用 geneformer tokenizer（gc104M 词典）tokenize
3. 搭「Geneformer → 扰动响应预测」的最简 head/finetune，对比 no-change 基线 → Gate 1 判定

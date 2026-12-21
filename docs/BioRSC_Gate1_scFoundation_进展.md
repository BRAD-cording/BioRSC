# BioRSC Gate 1 · scFoundation 换 backbone 进展（2026-12-20）

## 已做

1. **scFoundation 加载**（`load_model_frommmf(ckpt, key='cell')`）：119.25M 参数，12 层 × hidden 768 × 12 头，gene_num 19266，pad id 103。
2. **基因对齐**：`OS_scRNA_gene_index.19264.tsv`（19,264 gene_name）与我们的 Norman 33,694 符号相交 **18,114**；扰动基因映射 **101/105**（同 Geneformer）。
3. **scFoundation gene-identity 探针**（`pos_emb` 768 维 → Ridge → Δ，5 折，同折）：
   - α=1e4：PCC 0.52738，overlap50 0.33723，MSE 0.00055
   - α=1e5：PCC 0.52775，overlap50 0.33921，MSE 0.00055
   - **无信号**（= train-mean 基线 0.5278；判别力 top-1 = 0.0099 = 随机 1/101）
   → 静态 gene embedding 探针在 scFoundation 上同样无扰动特异信号（预期：这是身份嵌入，不是上下文表示）。
4. **scFoundation cell embedding 实测（速度）**：
   - `scf_embed_control.py`：`P @ X` 对齐到 19,264 基因 → raw counts（1e4 归一化）→ tokenize（tmpdata + [4, log10(total)]，tgthighres=t4）→ `gatherData` 压缩非零基因 → `token_emb + pos_emb` → encoder → 4 段 pooling（[-1],[-2],max,mean）→ **3072 维 cell embedding**
   - 64 个 control cell 实测：len 2608-3716，**总耗时 5.8 s**（GPU1）→ 2,000 个约 3 分钟，11,855 个约 20 分钟，完全可行
   - 已存：`/home/ubuntu/bior/work/scf_control_cell_emb.pt`（64×3072）

## 结论 / 下一步

- **换 backbone 后仍需做真正的 PertAdapt 适配**：PertAdapt 的关键件是
  ① **full gene-spectrum 上下文表示 F(x_c)**（scFoundation 有，已可用），② **GO 图编码的扰动条件**（GEARS encoder），③ GO-相似掩码多头注意 + adaptive loss。
- 仅靠 gene identity embedding 探针在 scFoundation 上同样失败 → 说明 **"静态基因嵌入 → Δ" 这条路不通**，必须走"上下文表示 + GO 条件编码"。
- **下一步（按 PertAdapt 复现）**：
  1. 取 scFoundation 全基因谱 F(x_c)（`output_type=gene`；N×D 表示）—— 需要跑 `get_embedding.py` 的 gene 分支（逐个基因或 gene_batch）；
  2. 下 GO 数据（NCBI gene2go + go-basic.obo）→ 构造 gene-GO 邻接 → 扰动编码器（GEARS 式 GNN / 或 GO-vector 投影）；
  3. PertAdapt adapter：Q = LN(F(x_c) + 1·p(c))，multi-head attention with GO-similarity mask，MLP → 预测受扰表达；adaptive loss（all-gene + top-20 DE）；
  4. 5 折按扰动划 → 判 Gate 1（PertAdapt 口径：top-20 DE MSE/Pearson vs no-change / linear / scFoundation alone）。

# Tokenizer Vocabulary Size Ablation Study

## 目标

系统研究词表大小 V 对 LLM 预训练效果的影响，通过干净的变量控制拆清 V 的三个作用通道：
1. **序列压缩**：V 增大 → 序列变短 → attention 计算量下降
2. **参数分配**：V 增大 → embedding/softmax 层参数膨胀 → 非词表层的相对 capacity 被挤压
3. **学习难度**：V 增大 → token 频率分布更不均衡 → 高频 token 更容易学，低频 token 更难学

与已有工作（Tao et al. NeurIPS 2024）的核心区别：**固定训练字节数而非 FLOPs**，从而解耦 V 的效应和训练数据量的混淆。

---

## 实验设计

### 硬件

- 1 台 8 卡 H20（96GB HBM3 per GPU）
- 每张卡独立跑一个实验，互不干扰（模型足够小，单卡即可）

### 模型配置

- 架构：标准 decoder-only Transformer（GPT-2 style 或 LLaMA style）
- **非词表参数量固定**：~0.8B（例如 24 层, hidden_dim=2048, 16 heads）
- 注意：改变 V 时只改 embedding 和 output projection 的大小，其余超参数完全不变
- 优化器：AdamW，lr=3e-4，cosine schedule，warmup 2000 steps
- bf16 混合精度训练
- Sequence length: 2048

### 词表配置

**初始候选网格**（Phase 0 中密采样，用于测 c(V)）：

| V     | 说明 |
|-------|------|
| 8K    | 极端下界 |
| 16K   | 接近字符级 |
| 24K   | Chung et al. 的起点 |
| 32K   | LLaMA 1/2 的选择 |
| 48K   | 中间点 |
| 64K   | GPT-2 量级 |
| 96K   | 中间点 |
| 128K  | LLaMA 3 的选择 |
| 196K  | Tao et al. 预测的 LLaMA2-70B 最优值附近 |
| 256K  | 极端上界 |

**最终 V 网格由 Phase 0 的 c(V) 分析结果决定**。根据压缩率曲线的收益递减拐点，裁剪为 6-8 个点用于 LLM 训练。Phase 0 只需要训 tokenizer + 跑编码统计，不需要 GPU，几分钟完成。

每个 V 的 tokenizer 在**同一份语料**上用 HuggingFace `tokenizers` 库训练。

### 训练数据

- **数据源**：SlimPajama（与 Tao et al. 一致，方便对比）
- **关键控制变量**：固定训练数据量为 **50B 字节（bytes）**，而非 token 数
  - 这意味着不同 V 的模型看到的 token 数不同（V 越大，token 数越少）
  - 但看到的**信息量相同**（相同的原始文本）
- 数据预处理：提前用每个 V 的 tokenizer 将数据 tokenize 为 numpy memmap 格式，训练时直接 load

### 重复实验

- 每个 V 配置跑 **3 个不同随机种子**
- 共计：8 个 V × 3 seeds = **24 个独立训练 run**

### 附加实验（可选扩展）

- **多语言对比**：准备两份数据配比——纯英文 vs 中英混合（70:30），在同样的 V 网格上各跑一轮
- **数据量缩放**：选 3 个代表性 V（32K/64K/128K），分别在 10B/25B/50B/100B 字节上训练，画 data scaling curve

---

## 代码结构

```
vocab-scaling/
├── configs/
│   └── base_config.yaml          # 模型和训练的 base 配置
├── scripts/
│   ├── prepare_tokenizer_corpus.py  # Phase 0: 抽取 tokenizer 训练语料
│   ├── train_tokenizers.py       # Phase 0: 为每个 V 训练 BPE tokenizer
│   ├── measure_compression.py    # Phase 0: 测量 c(V)
│   ├── preprocess_data.py        # Phase 1: 将原始数据 tokenize 为 memmap
│   ├── train.py                  # Phase 2: 主训练脚本（单卡）
│   ├── run_ablation.sh           # Phase 2: 批量启动所有实验
│   └── eval.py                   # Phase 3: 评估脚本
├── analysis/
│   ├── fit_compression.py        # Phase 0: c(V) 拟合 + V 网格建议
│   ├── compute_metrics.py        # Phase 4: 计算各类指标
│   ├── plot_results.py           # Phase 4: 生成论文图表
│   └── decompose_loss.py         # Phase 4: Loss 分解分析
├── data/
│   ├── raw/                      # SlimPajama 原始数据
│   ├── tokenizer_corpus.txt      # Phase 0: tokenizer 训练语料
│   └── tokenized/                # 各 V 对应的 memmap
├── tokenizers/                   # 训练好的 tokenizer 文件
├── checkpoints/                  # 训练 checkpoint
├── results/                      # 实验结果（含 Phase 0 的 c(V) 分析）
└── README.md
```

---

## 详细任务分解

### Phase 0: c(V) 压缩率分析（先行实验，不需要 GPU）

**这是整个项目的第一步。** 在训练任何 LLM 之前，先测出 c(V) 的经验曲线，用于：
1. 验证 V 的网格设计是否合理（收益递减的拐点在哪）
2. 决定是否需要加密或裁剪某些 V 区间
3. 为后续 compute decomposition 提供 c(V) 的参数化拟合

#### Task 0.1: 准备 tokenizer 训练语料

```python
# scripts/prepare_tokenizer_corpus.py
# 从 SlimPajama 中抽取 ~1GB 文本作为 tokenizer 训练语料
# 注意：这个子集要有足够的领域多样性（均匀采样各 domain）
# 输出：data/tokenizer_corpus.txt
```

#### Task 0.2: 训练全部 tokenizer

```python
# scripts/train_tokenizers.py
# 输入：data/tokenizer_corpus.txt，V 列表
# 输出：每个 V 对应的 tokenizer 文件保存到 tokenizers/bpe_{V}/ 目录
# 使用 HuggingFace tokenizers 库的 BpeTrainer
# 所有 tokenizer 使用完全相同的训练语料和配置（只有 vocab_size 不同）
# pre-tokenization: 使用 ByteLevel pre-tokenizer（与 GPT-2 一致）
#
# 初始 V 网格（密采样，后续根据 c(V) 曲线裁剪）：
# V_list = [8K, 16K, 24K, 32K, 48K, 64K, 96K, 128K, 196K, 256K]
```

#### Task 0.3: 测量 c(V) 并分析

```python
# scripts/measure_compression.py
# 输入：所有训练好的 tokenizer，一份独立的测试文本（~100MB，从 SlimPajama 中抽取，与 tokenizer 训练语料不重叠）
# 对每个 V 的 tokenizer：
#   1. 编码测试文本，统计总 token 数
#   2. 计算 compression ratio: c(V) = total_bytes / total_tokens
#   3. 计算 fertility: 平均每个空格分隔词被切成多少 token
#   4. 统计词表质量：token 平均长度、最长 token、单字节 token 占比
#
# 输出：
#   - results/compression_stats.csv（每行一个 V，列为各指标）
#   - results/compression_curve.png（V vs bytes/token 曲线）
```

#### Task 0.4: 拟合 c(V) 并确定最终 V 网格

```python
# analysis/fit_compression.py
# 输入：results/compression_stats.csv
# 分析：
#   1. 对 c(V) 做幂律拟合：c(V) = α · V^β，报告 α, β, R²
#   2. 计算 c(V) 的边际收益：Δc / ΔV，找到收益递减拐点
#   3. 将 c(V) 代入 compute 公式，预测不同 V 下 attention 和 embedding 的 FLOPs 占比
#   4. 基于以上分析，输出建议的最终 V 网格（6-8 个点）
#
# 输出：
#   - results/compression_fit.png（拟合曲线 + 残差）
#   - results/compute_decomposition_predicted.png（预测的 FLOPs 分解）
#   - 打印建议的最终 V 网格到 stdout
#
# 决策规则：
#   - 如果某两个相邻 V 的 c(V) 差异 < 2%，删掉其中一个
#   - 如果某个区间 c(V) 变化剧烈，在该区间加密采样
#   - 最终保留 6-8 个 V 用于 LLM 训练
```

**Phase 0 完成后的 checkpoint：**
- 拿到 c(V) 曲线和拟合参数
- 确定最终 V 网格
- 对 attention vs embedding 的 compute trade-off 有了定量预测
- 以上所有结果不依赖任何 LLM 训练，可独立验证

---

### Phase 1: 基础设施搭建

#### Task 1.1: 训练框架

实现一个轻量的单卡预训练框架，不需要 Megatron/DeepSpeed 的复杂度。

要求：
- 基于 PyTorch，尽量少的外部依赖
- 支持从 YAML 配置文件读取所有超参数
- 支持 bf16 混合精度（`torch.autocast`）
- 支持 gradient accumulation（有效 batch size = 512K tokens）
- Checkpoint 保存和恢复
- WandB 日志记录（loss, lr, throughput, gradient norm）
- **关键**：模型定义时，非词表参数量必须与 V 无关。改变 V 只影响 `nn.Embedding` 和 output `nn.Linear` 的大小

模型具体配置：
```yaml
model:
  n_layers: 24
  hidden_dim: 2048
  n_heads: 16
  ffn_dim: 5632        # ~2.75x hidden_dim (SwiGLU)
  max_seq_len: 2048
  activation: swiglu
  norm: rmsnorm
  rope: true
  # V 由命令行参数传入，从 Phase 0 确定的最终网格中选取
```

#### Task 1.2: 数据预处理脚本

```python
# scripts/preprocess_data.py
# 输入：原始文本、tokenizer 路径（Phase 0 产出）、目标字节数
# 输出：tokenized numpy memmap 文件
# 流程：
#   1. 从 SlimPajama 中读取原始文本，直到累计字节数达到目标（50B bytes）
#   2. 记录使用的原始文本范围（所有 V 必须使用完全相同的原始文本）
#   3. 用对应的 tokenizer 编码，拼接为连续 token 序列
#   4. 保存为 memmap，同时记录 token 总数
#   5. 验证：token_count * c(V) ≈ 50B bytes（与 Phase 0 的 c(V) 交叉验证）
```

### Phase 2: 核心实验

#### Task 2.1: 批量实验脚本

```bash
# scripts/run_ablation.sh
# 在 8 张卡上并行跑实验
# 每轮 8 个实验，分 3 轮完成 24 个 run
# 每个 run 的命令格式：
# CUDA_VISIBLE_DEVICES=$gpu python scripts/train.py \
#   --config configs/base_config.yaml \
#   --vocab_size $V \
#   --tokenizer_path tokenizers/bpe_${V}/ \
#   --data_path data/tokenized/V${V}/ \
#   --seed $seed \
#   --wandb_group "vocab_ablation" \
#   --wandb_name "V${V}_seed${seed}" \
#   --output_dir checkpoints/V${V}_seed${seed}/
```

#### Task 2.2: 训练过程记录

每个 run 需要记录以下指标：
- 每 100 steps 记录一次：
  - training loss（**normalized loss**：除以 log(V) 使不同 V 可比，参照 Tao et al.）
  - raw loss（不做 normalization）
  - learning rate
  - gradient norm
  - throughput (tokens/sec, bytes/sec)
  - 当前已处理的字节数和 token 数
- 每 2000 steps 保存一次 checkpoint

### Phase 3: 评估

#### Task 3.1: Validation Loss

- 准备一个固定的 held-out validation set（从 SlimPajama 中抽取，与训练数据不重叠）
- 计算两种 loss：
  1. **Normalized loss**（bits per byte）：使得不同 V 的模型在相同度量下可比
  2. **Per-token loss**：按 token 频率分桶（top-100, 100-1000, 1000-10000, 10000+），报告每个桶的平均 loss

#### Task 3.2: 下游任务评估

使用 lm-evaluation-harness 评估以下 benchmark（与 Tao et al. 对齐）：
- ARC-Challenge
- ARC-Easy
- HellaSwag
- PIQA
- WinoGrande
- MMLU (5-shot)

#### Task 3.3: 压缩率统计

对每个 V 的 tokenizer，在 validation set 上计算：
- bytes/token (compression ratio)
- fertility (tokens per word)
- 按语言/领域分别统计（如果做了多语言实验）

### Phase 4: 分析

#### Task 4.1: 核心图表

生成以下图表（用 matplotlib，publication quality）：

1. **V vs normalized loss 曲线**
   - X 轴：V（log scale）
   - Y 轴：final normalized validation loss（bits per byte）
   - 每个点 3 seeds 的均值 ± std
   - 与 Tao et al. 的 IsoFLOPs 结果对比

2. **V vs compression ratio 曲线**
   - 实测 c(V) 曲线
   - 尝试幂律拟合：c(V) = α · V^β
   - 报告拟合参数和 R²

3. **Compute decomposition 图**
   - 对每个 V，柱状图分解实际 FLOPs 为：attention, FFN, embedding, output projection
   - 展示 V 变化时各部分的占比变化

4. **Per-frequency-bin loss 分析**
   - X 轴：token 频率桶
   - Y 轴：per-token loss
   - 不同 V 的曲线叠加
   - 验证 Chung et al. 的发现：大 V 主要降低高频 token 的 loss

5. **参数效率曲线**
   - X 轴：总参数量（含词表参数）
   - Y 轴：normalized loss
   - 展示同样增加参数量，加在词表上 vs 加在 transformer 层上的效果差异

6. **（如果做了多语言实验）语言级别的 fertility 和 loss 对比**

#### Task 4.2: Loss 分解分析

```python
# analysis/decompose_loss.py
# 核心分析：将 V 对 loss 的影响分解为三个通道
#
# 方法：
# 1. 压缩通道：固定模型能力，loss 随序列长度的变化
#    - 用同一个 V=32K 的模型，人为截断输入到不同长度，观察 loss 变化
#    - 这给出 "如果模型一样好，光是序列变短能省多少 loss"
#
# 2. 参数通道：V 变大后，embedding 参数占比增加，非词表参数的有效 capacity 相对下降
#    - 对比 "V=128K 的完整模型" vs "V=32K 但非词表参数等量减少使总参数一致的模型"
#
# 3. 学习难度通道：token 频率分布变化的影响
#    - 对每个 V，计算 token 频率分布的熵
#    - 与 per-bin loss 的变化做关联分析
```

---

## 依赖

```
# Python 环境
torch>=2.1
tokenizers>=0.15
transformers  # 仅用于 evaluation
datasets      # 加载 SlimPajama
numpy
wandb
matplotlib
scipy         # 曲线拟合
lm-eval       # lm-evaluation-harness
pyyaml
```

---

## 时间预估

| Phase | 耗时 | 说明 |
|-------|------|------|
| **Phase 0: c(V) 分析** | **半天** | **训 tokenizer + 测压缩率 + 拟合 + 确定 V 网格。不需要 GPU。先做这步。** |
| Phase 1: 基础设施 | 3-5 天 | 搭训练框架 + 数据预处理 |
| Phase 2: 核心实验 | 1 天 | 24 个 run，8 卡并行，3 轮 |
| Phase 3: 评估 | 1 天 | 下游 benchmark 评估 |
| Phase 4: 分析 | 2-3 天 | 图表生成 + loss 分解 + 撰写 |
| **总计** | **~1.5 周** | Phase 0 的结果指导后续所有 Phase 的设计决策 |

---

## 注意事项

1. **数据一致性是最重要的控制变量**。所有 V 配置必须使用完全相同的原始文本字节流，只是 tokenization 不同。在 `preprocess_data.py` 中要严格保证这一点。

2. **Normalized loss 的计算方式**。不同 V 的 raw cross-entropy loss 不可直接比较（因为 V 越大，预测空间越大，raw loss 天然越高）。参照 Tao et al. 的做法，使用 bits per byte 作为统一度量：`bits_per_byte = raw_loss * tokens_in_seq / bytes_in_seq / ln(2)`。

3. **不要用 FLOPs 做控制变量**。这是本工作区别于 Tao et al. 的核心。我们固定字节数，让不同 V 的模型自然产生不同的 FLOPs，然后分析 FLOPs 的结构性差异。

4. **Gradient accumulation 的设置**。因为不同 V 的序列长度不同，要确保有效 batch size 按 bytes（而非 tokens）对齐。建议：固定 micro_batch_size × seq_len × grad_accum_steps 对应的字节数一致。

5. **Tokenizer 训练在 Phase 0 完成**。所有 tokenizer 在 Phase 0 中训练并验证，后续 Phase 直接使用。训练应在几分钟内完成。使用 `tokenizers` 库的 `BpeTrainer`，在一个 subset（~1GB 文本）上训练即可。

6. **Phase 0 是整个项目的门控节点**。Phase 0 的 c(V) 结果直接决定后续 LLM 训练的 V 网格。在 Phase 0 完成之前，不要开始 Phase 1 的数据预处理（因为 V 网格可能会调整）。

7. **WandB 日志要结构化**。所有 run 放在同一个 wandb project 下，用 group 和 tag 区分。方便后续批量拉数据做分析。

# CARSQL

Schema Linking 与 DoRA 微调的开源代码实现

## 项目结构

```
LW_GitHub/
├── fine/                           # DoRA 续训模块
│   ├── fine_code_dora_continue.py  # DoRA 继续训练主脚本
│   └── train.jsonl                 # 训练数据软链接
├── index/                          # Schema Linking 模块
│   ├── datasets/
│   │   └── BuildIndex.py           # 数据库索引构建器
│   ├── check_link_mix.py           # BGE + SPLADE 混合链接评估
│   ├── link_bge.py                 # BGE N-gram Schema Linker
│   └── link_splade.py              # SPLADE Schema Linker (含 Track A/B/C)
└── main.py                         # 示例入口
```

## 模块说明

### 1. DoRA 续训模块 (fine/)

用于对 Meta-Llama-3-8B-Instruct 模型进行 DoRA (Weight-Decomposed LoRA) 继续训练。

**主要配置：**
- 模型路径: `Meta-Llama-3-8B-Instruct`
- 训练数据: `train.jsonl`
- LoRA Rank: 32
- Context Length: 8192

**运行方式：**
```bash
cd fine
python fine_code_dora_continue.py
```

### 2. Schema Linking 模块 (index/)

实现数据库 Schema 链接功能，支持从自然语言查询中检索匹配的数据库列值。

#### BuildIndex.py

构建数据库索引，支持 Track A (短文本实体) 和 Track B (长文本描述) 分类。

**使用方式：**
```bash
python -m index.datasets.BuildIndex --db_path /path/to/database.db --db_id your_db_id
```

#### link_bge.py

基于 BGE-M3 模型的 N-gram 语义检索链接器。

**特性：**
- N-gram 生成 (1~4 gram)
- 向量化检索
- 归一化处理

#### link_splade.py

基于 SPLADE 模型的混合检索链接器，包含三个 Track：

- **Track A**: 模糊匹配 (Fuzzy Matching) - 处理拼写错误
- **Track B**: BM25 词项检索 - 词法匹配
- **Track C**: SPLADE 语义稀疏向量 - 语义理解

#### check_link_mix.py

BGE 和 SPLADE 的混合评估脚本，进行权重网格搜索优化。

**配置路径：**
- 数据集: `data/dev_processed.json`
- BGE 索引: `data/indices_spider`
- SPLADE 索引: `data/indices_spider`

## 数据依赖

本项目依赖以下数据文件，请确保路径正确：

```
LW_GitHub/
├── data/
│   ├── fine_train_new.jsonl        # DoRA 训练数据
│   ├── dev_processed.json          # 评估数据集
│   └── indices_spider/             # 数据库索引目录
│       └── {db_id}/
│           ├── track_a.pkl
│           ├── track_b.pkl
│           ├── track_c.pkl
│           ├── index.faiss
│           └── doc_map.pkl
└── models/
    ├── LLM-Research/Meta-Llama-3-8B-Instruct/
    ├── bge-m3/
    └── splade/
```

## 环境依赖

```
mlx-lm
sqlglot
pandas
faiss-cpu / faiss-gpu
torch
sentence-transformers
rapidfuzz
rank-bm25
transformers
dateutil
tqdm
pyyaml
```

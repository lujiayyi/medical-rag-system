# Medical RAG v2: RJUA-QA 三范式临床评测平台

本项目在权威中文泌尿外科临床推理数据集 **RJUA-QA**（上海仁济医院 × 蚂蚁集团，[`alipay/RJU_Ant_QA`](https://github.com/alipay/RJU_Ant_QA)）上，使用同一套本地量化生成模型（默认 `Qwen/Qwen3-8B` 4-bit，兼容 `Qwen/Qwen3.5-9B`，适配 **Google Colab T4 16GB**），对三种代表性知识增强范式进行统一对照评测：

1. **Classic Hybrid RAG**（`src/engines/hybrid_rag.py`）
   - `BAAI/bge-m3` 稠密向量检索（FAISS）+ `BM25` 词法检索 + `RRF` 融合 + `BAAI/bge-reranker-v2-m3` 精排。
2. **LLM Wiki**（`src/engines/llm_wiki.py`，Karpathy 范式）
   - 离线由 LLM 将原始临床证据增量编译为持久化、双向链接的 Markdown Wiki（`index.md`、`diseases/*.md`、`sources/*.md`、`log.md`）；查询时由 Agent 浏览目录并沿 `[[wikilinks]]` 导航推理。
3. **SAG2**（`src/engines/sag2.py`，无向量多跳 RAG）
   - **零 Embedding、零向量库、零离线模型调用**：构建轻量 SQLite 词法倒排索引（隐式 passage-term 超图）；查询时通过轻量决策打分器（Cross-Encoder 概率门控）与高 IDF 医学术语动态激活进行迭代多跳检索。

---

## 目录结构

```text
medical-rag-system/
├── notebooks/
│   └── colab_rjua_benchmark.ipynb   # Google Colab T4 一键运行与可视化 Notebook
├── src/
│   ├── config.py                    # 统一配置（支持持久化到 Google Drive）
│   ├── data/
│   │   └── rjua_loader.py           # 自动拉取 RJUA-QA 并构建去重统一知识库
│   ├── models/
│   │   ├── llm.py                   # 4-bit Qwen2.5-7B 本地加载器 + Token/延迟统计
│   │   └── retrievers_models.py     # BGE-M3 Embedder & BGE-Reranker Decision Scorer
│   ├── engines/
│   │   ├── base.py                  # 统一引擎接口与临床三段式 Prompt/解析器
│   │   ├── hybrid_rag.py            # 引擎 1：Classic Hybrid RAG
│   │   ├── llm_wiki.py              # 引擎 2：LLM Wiki
│   │   └── sag2.py                  # 引擎 3：SAG2 无向量多跳 RAG
│   └── evaluation/
│       ├── metrics.py               # Disease F1 / Advice F1 / Context Recall & MRR / 成本统计
│       └── benchmark.py             # 支持断点续跑的三引擎评测主程序
└── tests/
    └── test_pipeline.py             # 本地 CPU 端到端自动化测试（Mock 模型）
```

---

## 快速开始

### 方式 A：Google Colab GPU 运行（推荐）
直接打开 [`notebooks/colab_rjua_benchmark.ipynb`](notebooks/colab_rjua_benchmark.ipynb)，选择 **T4 GPU** 运行时，按顺序执行单元格即可完成：
- 挂载 Google Drive（索引、编译好的 Markdown Wiki 与评测结果自动断点续跑持久化）
- 自动下载 `alipay/RJU_Ant_QA`
- 分别建库并跑通 Hybrid RAG / SAG2 / LLM Wiki 三方对照评测
- 自动生成 `summary.csv`、`summary.md` 与 `comparison.png`

### 方式 B：命令行运行
```bash
pip install -r requirements.txt

# GPU 评测（默认先测 50 条）
python -m src.evaluation.benchmark \
  --engines hybrid_rag sag2 llm_wiki \
  --limit 50 \
  --base-dir ./runs/rjua_exp1
```

### 本地 CPU 冒烟测试
```bash
pytest -v
```

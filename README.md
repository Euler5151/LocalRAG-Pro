# LocalRAG-Pro

> 本地单模态知识库问答系统 —— HybridSearch + LocalReranker + char 级页码溯源 + 5 类 Query 自动改写

## 目录结构

```
LocalRAG-Pro/
├── main.py              # CLI: build / benchmark / query / chat
├── splitter.py          # 6 种切片策略 (greedy / fixed / sentence / llm / sliding / adaptive)
├── page_tracker.py      # char 级页码溯源 + start_index 众数取页
├── retriever.py         # HybridRetriever (BM25 + Vector 加权融合) + LocalReranker (bge-reranker-large)
├── embeddings.py        # DashScope / BGE-M3 / GTE-Qwen2 三种 Provider 可切换
├── query_rewriter.py    # 5 类 Query 自动识别路由 (上下文依赖 / 对比 / 模糊指代 / 多意图 / 反问)
├── config.yaml          # 统一配置
├── requirements.txt
└── data/
    ├── pdfs/            # 放原始 PDF
    └── vectors/         # FAISS 索引 (运行时重建, 不入库)
```

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 配置 API Key
copy .env.example .env
# 然后编辑 .env, 填入你的 DASHSCOPE_API_KEY

# 3. 把 PDF 放进 data/pdfs/

# 4. 构建索引 + 测试
python main.py build
python main.py query "客户经理被投诉扣多少分"
python main.py benchmark          # 对比 6 种切片策略
python main.py chat               # 交互式多轮对话 (测试 Query 改写)
```

## 检索评估

`benchmarks/qa_eval.jsonl` 包含 20 条基于制度 PDF 标注的问题 (问题 / 期望页码 / 答案关键词)。

```bash
python benchmarks/eval_retrieval.py                  # MultiQuery + Hybrid + Rerank
python benchmarks/eval_retrieval.py --no-multi-query # 只评估单查询检索
python benchmarks/eval_retrieval.py --top-k 3
```

输出 Hit@k、MRR、关键词召回、页码命中 (允许跨页区间)。

评估集:

- `benchmarks/qa_eval.jsonl`: 20 条制度 PDF 问题
- `benchmarks/wiki_eval.jsonl`: 22 条 Agent 主题问题 (需把额外 Markdown 语料放入 `data/wiki/`, 该目录递归扫描且不入库)

```bash
python benchmarks/eval_retrieval.py --qa benchmarks/wiki_eval.jsonl
python benchmarks/eval_retrieval.py --qa benchmarks/wiki_eval.jsonl --fusion rrf
```

当前 124 chunk 混合语料下, PDF 集 Hit@1=100%, Wiki 集 Hit@1=86.36%, MRR@4=0.9318。RRF 已作为可选融合方式实现, 但在该评估集上未带来提升, 默认仍使用 weighted。

## 核心亮点

| 能力 | 说明 |
|------|------|
| **char 级页码溯源** | PyMuPDF 拿到每个 chunk 在原文里的 start_index，start_index 在每页覆盖量的众数 = 该 chunk 的页码。比 line counting 精确得多 |
| **HybridSearch** | BM25 (jieba 分词) + FAISS 稠密向量按 alpha 加权融合，默认 alpha=0.5 |
| **LocalReranker** | 本地 `BAAI/bge-reranker-large` 精排，默认 top_k=5 |
| **MultiQueryRetriever** | DashScope qwen-plus 生成 3 个查询变体，合并去重后再 Hybrid + Rerank |
| **5 类 Query 改写** | 上下文依赖自动补全、对比问句拆分、模糊指代展开、多意图分离、反问转陈述句 |
| **三级降级模型加载** | 用户指定路径 → 本地常见路径扫描 → HuggingFace 自动下载 (通过 hf-mirror.com) |

## Embedding 切换

```yaml
# config.yaml
embedding:
  provider: dashscope          # 或 bge-m3 / gte-qwen2
  bge_m3:
    model_dir: ""              # 留空自动下载
```

## 检索流水线

```
用户 query
  → QueryRewriter (5 类自动改写)
  → MultiQuery (3 变体)
  → 每个变体走 HybridSearch (BM25 + Vector)
  → 合并去重
  → LocalReranker 精排
  → LLM 生成最终回答 (带页码标注)
```

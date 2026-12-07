# LocalRAG-Pro

> 本地单模态知识库问答系统 —— HybridSearch + LocalReranker + char 级页码溯源 + 5 类 Query 自动改写

## 项目定位与核心优势

四个项目里的「检索质量工程」底座：不做多引擎编排、不做多模态，只把单路检索的每个环节做到可测量、可归因、可替换。

| 优势 | 具体做法与实测 |
|------|----------------|
| **可量化的检索工程** | 20 条制度 PDF 问答标注 + 22 条 Wiki 标注 + 2 组方向对照；PDF 集严格 Hit@1 100%，Wiki 集严格 Hit@1 86.36%、MRR@4 0.9318，加入人工等价标注后语义 Hit@1 95.45%、MRR@4 0.9773 |
| **char 级页码溯源** | 用 PyMuPDF 取每个 chunk 的 `start_index`，以「该位置在各页的覆盖量众数」定页；跨页 chunk 记录页码区间，比按行数估算精确 |
| **5 类 Query 自动改写** | 上下文依赖补全、对比问句拆分、模糊指代展开、多意图分离、反问转陈述，由 `query_rewriter.py` 判定后分路处理 |
| **MultiQuery + Hybrid + Rerank 三段召回** | jieba 分词 BM25 + FAISS 稠密向量按 alpha 融合，3 个查询变体合并去重后交本地 `bge-reranker-large` 精排 |
| **融合策略可切换** | weighted 与 RRF 两种融合都实现并对比过，当前评估集上 RRF 未带来提升，默认保留 weighted，结论写在 README 而不是只留默认值 |
| **Embedding 可替换** | DashScope / BGE-M3 / GTE-Qwen2 三种 Provider 一行配置切换，便于横向比较向量模型 |
| **三级降级模型加载** | Reranker 依次尝试「用户指定路径 → 本地常见路径扫描 → HuggingFace 自动下载（走 hf-mirror.com）」，缺少本地权重时不直接失败 |
| **被复用为底座** | Enterprise-RAG-Platform 内置本项目五个模块的稳定快照，说明模块边界清晰、可独立复用 |

**在四个项目中的定位**：它是检索底座，优势在「测得准、调得动、可替换」；需要多引擎编排看 Enterprise，需要图文同库看 Multimodal，需要复杂表格看 Table-RAG。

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
├── benchmarks/
│   ├── eval_retrieval.py    # 严格关键词 / 语义等价 / 方向对照评估
│   ├── qa_eval.jsonl        # 20 条制度 PDF 标注
│   ├── wiki_eval.jsonl      # 22 条 Wiki 标注与人工等价表达
│   └── direction_eval.jsonl # 2 组正反方向、共 4 问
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

### GPU 加速 (可选)

Reranker 加载时会自动选择设备: 检测到可用 CUDA 就用 GPU, 否则回落到 CPU, 不需要改代码。Windows 上 `pip install torch` 默认可能是 CPU 版, 想用 GPU 需要装 CUDA 版:

```bash
# RTX 50 系 (Blackwell, sm_120) 需要 cu128 及以上
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

验证:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

`python main.py query ...` 启动时若打印 `[Reranker] 加载完成, 使用设备: cuda` 即已生效。GPU 只加速本地 `bge-reranker-large` 精排, Embedding 与 LLM 仍走 DashScope 云端; 若要让 Embedding 也本地化, 把 `config.yaml` 的 `embedding.provider` 改为 `bge-m3` 或 `gte-qwen2` 并准备对应权重。

## 检索评估

`benchmarks/qa_eval.jsonl` 包含 20 条基于制度 PDF 标注的问题 (问题 / 期望页码 / 答案关键词)。

```bash
python benchmarks/eval_retrieval.py                  # MultiQuery + Hybrid + Rerank
python benchmarks/eval_retrieval.py --no-multi-query # 只评估单查询检索
python benchmarks/eval_retrieval.py --top-k 3
```

输出 Hit@k、MRR、关键词召回、页码命中 (允许跨页区间)。有人工等价标注时，同时输出语义等价 Hit@k / MRR；带 `direction_pair` 时，输出双向语义 Hit@1 的方向对照结果。

评估集:

- `benchmarks/qa_eval.jsonl`: 20 条制度 PDF 问题
- `benchmarks/wiki_eval.jsonl`: 22 条 Agent 主题问题 (需把额外 Markdown 语料放入 `data/wiki/`, 该目录递归扫描且不入库)
- `benchmarks/direction_eval.jsonl`: CLI↔MCP、Hermes↔OpenClaw 两组比较方向对照

`semantic_keyword_groups` 使用人工确认的等价表达，任一组内关键词全部出现才计算语义命中，不调用 LLM 判断，也不改变严格关键词指标。

```bash
python benchmarks/eval_retrieval.py --qa benchmarks/wiki_eval.jsonl
python benchmarks/eval_retrieval.py --qa benchmarks/wiki_eval.jsonl --fusion rrf
python benchmarks/eval_retrieval.py --qa benchmarks/direction_eval.jsonl
```

当前 124 chunk 混合语料下, PDF 集严格 Hit@1=100%；Wiki 集严格 Hit@1=86.36%、MRR@4=0.9318，加入2条人工等价标注后的语义 Hit@1=95.45%、MRR@4=0.9773。方向对照为1/2组双向语义 Hit@1，仅 CLI↔MCP 的 MCP 优势问法仍存在精排方向偏差；正确证据仍在 Top-2，因此暂不调整 Reranker，保留该对照集持续监测。RRF 已作为可选融合方式实现, 但在该评估集上未带来提升, 默认仍使用 weighted。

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

## 许可

本项目采用 [MIT](LICENSE) 许可证。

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

## 模块职责

| 文件 | 职责 | 核心类 / 函数 |
|------|------|--------------|
| `config.yaml` | 所有可调参数集中配置 | 切片、检索、改写、LLM、路径 |
| `main.py` | CLI 编排层 | `cmd_build`, `cmd_query`, `cmd_chat`, `cmd_benchmark` |
| `splitter.py` | 6 种切片策略与统一入口 | `ChunkManager`, `greedy_split_text` |
| `page_tracker.py` | 字符级页码映射, 众数定页 | `extract_pdf_with_page_mapping`, `assign_pages_to_chunks` |
| `embeddings.py` | 3 种 Embedding Provider | `DashScopeProvider`, `BGEM3Provider`, `GTEQwen2Provider` |
| `retriever.py` | 索引构建持久化、混合检索、本地精排、MultiQuery | `KnowledgeBase`, `HybridRetriever`, `LocalReranker` |
| `query_rewriter.py` | 5 类 Query 识别与改写 | `QueryRewriter` |
| `benchmarks/eval_retrieval.py` | 检索质量评估 | Hit@k / MRR / 页码命中 / 语义等价 / 方向对照 |

模块依赖单向, 无循环: `main.py` 调用 `splitter` / `page_tracker` / `retriever` / `query_rewriter`, `retriever` 使用 `embeddings`。这也是 Enterprise-RAG-Platform 能直接内嵌其五个模块快照的原因。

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

## 项目逻辑

### build: 建索引

```
data/pdfs/*.pdf + *.md + data/wiki/**/*.md
        |
        +- PDF --> extract_pdf_with_page_mapping
        |            逐页 PyPDF2.extract_text
        |            同时生成 char_page_mapping (每个字符属于第几页)
        |
        +- MD  --> 直接读原文, char_page_mapping 全部填 0 (表示无页码)
                      |
        ChunkManager.split(strategy="greedy")
                      |
        assign_pages_to_chunks (三级匹配定位起点 -> 取覆盖页众数)
                      |
        打上 source 文件名 -> 汇总所有文件的 chunk
                      |
        KnowledgeBase.build (每批 16 条调 DashScope Embedding)
                      |
        data/vectors/  index.faiss + chunk_records.pkl + chunk_contents.pkl
```

页码不是「chunk 起始字符所在页」, 而是 chunk 覆盖的所有字符中出现次数最多的页, 用来解决 overlap 场景下的页码漂移; 同时记录 `page_start/page_end`, 支持跨页 chunk 标注为「第 5-6 页」。原文中找不到 chunk 时逐级降级: 原样匹配 -> 前 80 字符匹配 -> 空白规范化后反推原位置。

### query / chat: 问答

```
用户 query
  → QueryRewriter (LLM 判定 5 类之一后分路改写)
  → MultiQuery (默认 3 变体, 失败退化为单查询)
  → 每个变体走 HybridSearch (BM25 + Vector, alpha=0.5)
  → 按 idx 合并去重
  → LocalReranker 精排 (有 CUDA 自动上 GPU)
  → LLM 生成最终回答 (带来源与页码标注)
```

`chat` 与 `query` 共用同一套流程, 区别只有两点: 组件只构建一次并复用; 把最近 10 行对话历史传给 QueryRewriter。回答 Prompt 使用原始问题而非改写后的问题, 改写结果只用于检索。

## 关键设计

1. **greedy 切片是「按段落贪心合并」**: 长段落先按中英文句读二次拆分, 单句仍超长才硬切; overlap 携带完整尾部段落或句子, 不是固定字符数; `min_chunk_len=50` 允许文档标题这类短块并入下一块。
2. **混合分数是「批内相对」的**: BM25 除以本次查询最高分, 向量用 `1 - dist/max_dist`, 其中 `max_dist` 是本次召回批次内的最大距离。因此 `hybrid_score` 只能用于排序, 不能跨查询比较, 也不代表真实相似度。
3. **RRF 是可选分支, 默认不启用**: 默认 `fusion: weighted`; 在当前评估集上 RRF 未带来提升, 结论保留在 README 与配置注释中。
4. **同一套检索流水线存在两份实现**: CLI 在 `cmd_query` 内联手写 MultiQuery -> Hybrid -> Rerank, 评估走 `KnowledgeBase.hybrid_multi_query_rerank`。两处逻辑等价但代码重复, 改动检索流程时必须同步修改两处。
5. **评估口径分三层**: 严格关键词命中、人工等价语义命中、页码命中 (允许跨页区间)。评估只跑检索、不调用生成, Hit@k 反映「证据能否被召回」, 与回答质量解耦。

## 配置项生效情况

| 配置 | 是否生效 | 备注 |
|------|---------|------|
| `embedding.provider` | 是 | `embedding.dashscope.model` 不会被读取, `DashScopeProvider` 固定用默认的 `text-embedding-v1` |
| `reranker.enabled / model_dir / top_k` | 是 | `model_dir` 留空时依次查 `BGE_RERANKER_DIR` 环境变量、`./models/bge-reranker-large`, 最后走 HF 镜像下载 |
| `splitter.*` | 是 | 只影响 build, 改完必须重建索引 |
| `retriever.hybrid.alpha / fusion` | 是 | weighted 或 rrf |
| `retriever.multi_query.enabled` | CLI 是 | 评估脚本读的是顶层 `multi_query_enabled`, 实际总是开启, 只能用 `--no-multi-query` 关闭 |
| `query_rewriter.model` | 是 | 改写用 qwen-max, 作答用 `llm.model` (qwen-plus), 两者不同 |
| `llm.qa_prompt` | 是 | 拒答约束写在这个模板里 |

## 阅读顺序

### 第一轮: 骨架 (先跑通再读)

1. 本文档的定位表、目录结构与快速开始。
2. `config.yaml` 全文, 先知道有哪些可调参数。
3. `main.py` 只看三个函数: `cmd_build` (L62-L155)、`_build_query_components` (L184-L233)、`cmd_query` (L248-L369)。

读完标准: 能在纸上画出 build 与 query 两条流程图。

### 第二轮: 核心逻辑 (按数据流顺序)

4. `splitter.py` 的 `greedy_split_text` (L44-L99), 其余 5 种策略只看输入输出差异。
5. `page_tracker.py` 全文, 重点是三级匹配 (L130-L149) 与众数取页 (L169-L174)。
6. `embeddings.py` 只看 `BaseEmbeddingProvider` 接口与工厂函数 (L183-L208)。
7. `retriever.py` 按 `LocalReranker` (L41-L127) -> `HybridRetriever.search` (L179-L228) -> `KnowledgeBase.build/save/load` (L291-L354) -> `_generate_multi_queries` (L441-L483) 的顺序。
8. `query_rewriter.py` 重点看 `auto_rewrite_and_execute` 的路由分支 (L241-L281)。

读完标准: 能回答「overlap 会导致什么错」「页码是怎么定出来的」「hybrid_score 为什么不能跨查询比较」。

### 第三轮: 可测量性

9. `benchmarks/eval_retrieval.py`, 对照 `benchmarks/qa_eval.jsonl` 的标注格式。
10. 运行 `python main.py benchmark` 对比 6 种切片策略的 chunk 长度分布; 再运行 `python benchmarks/eval_retrieval.py` 看 Hit@1 / MRR / 页码命中分别对应代码的哪一段。

### 最小路径

时间有限时只读三处: `config.yaml` -> `main.py` 的 `cmd_build`/`cmd_query` -> `retriever.py` 的 `search`/`rerank`。这已覆盖约 80% 的项目逻辑, `page_tracker.py` 是唯一需要逐行细读的算法文件。

## 许可

本项目采用 [MIT](LICENSE) 许可证。

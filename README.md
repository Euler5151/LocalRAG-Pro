# LocalRAG-Pro

本地单模态知识库问答系统: 覆盖 PDF / Markdown 解析、切片、字符级页码溯源、BM25 + 向量混合检索、本地精排、5 类 Query 改写, 并用离线标注集量化检索效果。

本文档面向第一次接触本仓库的读者, 目标是让您在 30 分钟内建立完整心智模型: 知道每个文件负责什么、数据怎么流动、改动哪里会影响什么。

## 项目概览

**定位**: 四个 RAG 项目中的检索底座。不做多引擎编排, 不做多模态, 只把单路检索的每个环节做到可测量、可归因、可替换。

**适合**: 需要带页码引用的文档问答; 需要对比切片 / 融合 / 精排策略的检索实验; 作为其他 RAG 项目的检索层。

**不适合**: 需要图表理解、视频检索、多工具编排或全局归纳的场景, 分别由 Multimodal-RAG、Enterprise-RAG-Platform 覆盖。

核心能力与实现方式:

- **切片不破坏语义**: 默认按段落 / 句子边界贪心合并, overlap 携带完整尾部句子。
- **页码可核对**: 逐字符记录所属页, chunk 取覆盖页的众数, 跨页记录区间。
- **双通道召回**: jieba 分词 BM25 与 FAISS 向量按 alpha 加权融合, 支持 RRF 备选。
- **精排**: 本地 bge-reranker-large 对候选重新打分, 有 CUDA 自动上 GPU。
- **问题改写**: 5 类 Query 自动判定后分路改写, 改善多轮追问和模糊指代。
- **效果可量化**: 严格关键词、语义等价、页码命中三层评估, 只跑检索不调用生成。

## 快速开始

环境: Python 3.9+, 一个 DashScope API Key (https://dashscope.console.aliyun.com/)。

```bash
# 1. 安装依赖
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 配置 Key (把 .env 里的 DASHSCOPE_API_KEY 换成自己的)
copy .env.example .env

# 3. 放入文档: data/pdfs/ 放 PDF, 也可放 .md 或用 data/wiki/ (递归扫描)
#    Markdown 无物理页码, 检索正常但引用显示"无页码"

# 4. 建索引 (会调用云端 Embedding, 产物写入 data/vectors/)
python main.py build

# 5. 单次问答
python main.py query "客户经理被投诉扣多少分"

# 6. 交互式多轮对话 (quit 退出, clear 清空历史)
python main.py chat
```

`build` 会打印每个文件切了多少 chunk、页码覆盖范围; `query` 会依次打印 Query 改写结果、MultiQuery 变体、粗召回数量、精排片段, 最后输出回答、来源文档与来源页码。

## 仓库结构与模块职责

```
LocalRAG-Pro/
├── main.py              # CLI 编排: build / query / chat / benchmark
├── config.yaml          # 切片、检索、改写、LLM、路径集中配置
├── splitter.py          # 6 种切片策略与 ChunkManager
├── page_tracker.py      # 字符级页码映射 + 众数定页
├── embeddings.py        # DashScope / BGE-M3 / GTE-Qwen2 三种 Provider
├── retriever.py         # KnowledgeBase + HybridRetriever + LocalReranker + MultiQuery
├── query_rewriter.py    # 5 类 Query 识别与改写
├── benchmarks/
│   ├── eval_retrieval.py    # Hit@k / MRR / 页码命中 / 语义等价 / 方向对照
│   ├── qa_eval.jsonl        # 20 条制度 PDF 标注
│   ├── wiki_eval.jsonl      # 22 条 Wiki 标注与人工等价表达
│   └── direction_eval.jsonl # 2 组正反方向、共 4 问
└── data/
    ├── pdfs/            # 原始 PDF / Markdown
    └── vectors/         # FAISS 索引 (运行时重建, 不入库)
```

| 文件 | 职责 | 改动入口 |
|------|------|---------|
| `main.py` | 命令行编排与输出格式 | 流程顺序、CLI 参数 |
| `config.yaml` | 所有可调参数 | 模型、切片、召回数量 |
| `splitter.py` | 切片策略 | 切块方式 |
| `page_tracker.py` | 页码判定 | 页码匹配与统计 |
| `embeddings.py` | 向量化 | 换 Embedding 模型 |
| `retriever.py` | 索引、检索、精排 | 融合策略、排序逻辑 |
| `query_rewriter.py` | Query 改写 | 改写 Prompt 与路由 |
| `benchmarks/eval_retrieval.py` | 检索评估 | 指标口径 |

依赖方向单向: `main.py` 调用 `splitter` / `page_tracker` / `retriever` / `query_rewriter`, `retriever.py` 使用 `embeddings.py`。没有循环依赖, 各文件可独立阅读。

## 数据流

### build: 文档到索引

```
data/pdfs/*.pdf + *.md + data/wiki/**/*.md
        |
        +- PDF --> extract_pdf_with_page_mapping
        |            逐页 PyPDF2.extract_text
        |            同步生成 char_page_mapping (每个字符属于第几页)
        |
        +- MD  --> 直接读原文, char_page_mapping 全部填 0 (无页码)
                      |
        ChunkManager.split(strategy="greedy")
                      |
        assign_pages_to_chunks (三级匹配定位起点 -> 覆盖页取众数)
                      |
        标注 source 文件名 -> 汇总所有文件的 chunk
                      |
        KnowledgeBase.build (每批 16 条调 DashScope Embedding)
                      |
        data/vectors/  index.faiss + chunk_records.pkl + chunk_contents.pkl
```

三个产物分工: `index.faiss` 存向量, `chunk_records.pkl` 存带页码的完整 chunk, `chunk_contents.pkl` 存纯文本。

页码判定是这一环的核心: 页码取 chunk 覆盖字符中出现次数最多的页, 而不是起始字符所在页, 以解决 overlap 导致的页码漂移; 同时记录 `page_start/page_end`, 跨页 chunk 可标注为「第 5-6 页」。若原文中找不到 chunk, 依次降级为原样匹配、前 80 字符匹配、空白规范化后反推位置。

### query / chat: 问题到回答

```
用户 query
  → QueryRewriter (LLM 判定 5 类之一后分路改写)
  → MultiQuery (默认 3 变体, 失败退化为单查询)
  → 每个变体 HybridSearch (BM25 + Vector, alpha=0.5)
  → 按 idx 合并去重
  → LocalReranker 精排 (保留 final_k 个)
  → LLM 生成回答 (附来源与页码)
```

`chat` 与 `query` 共用同一条链路, 差异只有两点: 组件只构建一次并复用; 改写时传入最近 10 行对话历史。回答 Prompt 使用原始问题而非改写后的问题, 改写结果只作用于检索。

## 关键实现约定

第一次读代码时, 以下几点最容易误解:

1. **greedy 切片是「按段落贪心合并」**: 长段落先按中英文句读二次拆分, 单句仍超长才硬切; overlap 携带完整尾部段落或句子, 不是固定字符数; `min_chunk_len=50` 允许文档标题这类短块并入下一块。
2. **混合分数是「批内相对」的**: BM25 除以本次查询最高分, 向量用 `1 - dist/max_dist`, 其中 `max_dist` 是本次召回批次内的最大距离。因此 `hybrid_score` 只能用于排序, 不能跨查询比较, 也不代表真实相似度。
3. **RRF 是可选分支, 默认不启用**: 默认 `fusion: weighted`; 在当前评估集上 RRF 未带来提升, 结论写在配置注释与本文档中。
4. **同一套检索流水线存在两份实现**: CLI 在 `main.py` 的 `cmd_query` 内联手写 MultiQuery → Hybrid → Rerank, 评估走 `retriever.py` 的 `KnowledgeBase.hybrid_multi_query_rerank`。两处逻辑等价但代码重复, 改动检索流程时必须同步修改两处。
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

## 常用配置速查

| 配置 | 默认值 | 作用 |
|------|--------|------|
| `splitter.strategy` | `greedy` | 切片策略: greedy / fixed_length / sentence_boundary / llm / sliding_window / adaptive |
| `splitter.chunk_size` | `1000` | 每块目标字符数 |
| `splitter.chunk_overlap` | `200` | 相邻块重叠字符数 |
| `retriever.hybrid.alpha` | `0.5` | 0 纯 BM25, 1 纯向量 |
| `retriever.multi_query.enabled` | `true` | 是否让 LLM 生成多个问法 |
| `retriever.initial_k` | `10` | 每个问法粗召回数量 |
| `retriever.final_k` | `4` | 精排后保留数量 |
| `embedding.provider` | `dashscope` | 可切换 `bge-m3` / `gte-qwen2` 本地模型 |
| `llm.model` | `qwen-plus` | 最终作答模型 |

切片相关配置只影响建索引, 修改后需重新运行 `python main.py build`。

### GPU 加速 (可选)

精排模型自动选择设备: 有可用 CUDA 就用 GPU, 否则用 CPU, 不需要改代码。

Windows 上 `pip install torch` 默认可能是 CPU 版, 需要手动装 CUDA 版:

```bash
# RTX 50 系 (Blackwell, sm_120) 需要 cu128 及以上
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 验证
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

运行 `python main.py query ...` 时, 若打印 `[Reranker] 加载完成, 使用设备: cuda` 即已生效。GPU 只加速本地精排, Embedding 与 LLM 仍走云端; 若要让 Embedding 本地化, 把 `embedding.provider` 改为 `bge-m3` 或 `gte-qwen2` 并准备对应权重。

## 运行与评估

```bash
# 切片策略对比: 每种策略的 chunk 数、平均长度、长短差异
python main.py benchmark

# 检索质量评估: 跑标注问题, 输出 Hit@k / MRR / 页码命中
python benchmarks/eval_retrieval.py
python benchmarks/eval_retrieval.py --no-multi-query
python benchmarks/eval_retrieval.py --qa benchmarks/wiki_eval.jsonl --fusion rrf
```

指标含义:

| 指标 | 含义 | 怎么读 |
|------|------|--------|
| Hit@k | 前 k 个结果中是否包含正确证据 | 越高越好 |
| MRR | 正确证据的名次倒数均值 | 越接近 1 越好 |
| 页码命中 | 引用的页码是否落在期望页区间 | 越高说明溯源越准 |
| 关键词召回 | chunk 覆盖了多少标注关键词 | 衡量证据完整度 |

当前 124 chunk 混合语料下: PDF 集严格 Hit@1 100%; Wiki 集严格 Hit@1 86.36%、MRR@4 0.9318, 加入人工等价标注后语义 Hit@1 95.45%、MRR@4 0.9773; 方向对照 1/2 组双向语义 Hit@1。

## 阅读顺序

### 第一轮: 建立骨架

1. 本文档的「数据流」与「关键实现约定」。
2. `config.yaml` 全文, 了解可调参数。
3. `main.py` 三个函数: `cmd_build` (L62-L155)、`_build_query_components` (L184-L233)、`cmd_query` (L248-L369)。

目标: 能画出 build 与 query 两条流程图。

### 第二轮: 按数据流读核心代码

4. `splitter.py` 的 `greedy_split_text` (L44-L99), 其余 5 种策略只看输入输出差异。
5. `page_tracker.py` 全文, 重点三级匹配 (L130-L149) 与众数定页 (L169-L174)。
6. `embeddings.py` 只看 `BaseEmbeddingProvider` 接口与工厂函数 (L183-L208)。
7. `retriever.py` 按 `LocalReranker` (L41-L127) → `HybridRetriever.search` (L179-L228) → `KnowledgeBase.build/save/load` (L291-L354) → `_generate_multi_queries` (L441-L483)。
8. `query_rewriter.py` 重点 `auto_rewrite_and_execute` 的路由分支 (L241-L281)。

目标: 能回答「overlap 会导致什么错」「页码怎么定」「hybrid_score 为什么不能跨查询比较」。

### 第三轮: 理解评估

9. `benchmarks/eval_retrieval.py`, 对照 `benchmarks/qa_eval.jsonl` 的标注格式。
10. 运行 benchmark 与 eval, 把指标与代码对应起来。

### 最小路径

`config.yaml` → `main.py` 的 `cmd_build` / `cmd_query` → `retriever.py` 的 `search` / `rerank`。这三处覆盖约 80% 的逻辑; `page_tracker.py` 是唯一需要逐行细读的算法文件。

## 常见问题

| 现象 | 原因 | 解决 |
|------|------|------|
| 未找到 `index.faiss` | 未建索引 | 先运行 `python main.py build` |
| 需要 `DASHSCOPE_API_KEY` | 未配置 Key | 复制 `.env.example` 为 `.env` 并填写 |
| 建索引耗时较长 | Embedding 走云端, 每个 chunk 都调用 | 正常现象; 减少文档或调大 `chunk_size` 可减少调用 |
| Reranker 下载缓慢 | 本地无模型权重 | 设置 `BGE_RERANKER_DIR` 指向本地目录, 或等待 hf-mirror 下载 |
| 日志显示 `使用设备: cpu` | 安装的是 CPU 版 PyTorch | 按「GPU 加速」重装 CUDA 版 |
| Markdown 显示「无页码」 | Markdown 无物理页 | 正常行为; 需要页码请用 PDF |
| 回答「根据现有知识库无法回答」 | 检索未召回足够证据 | 换问法, 或确认文档已放入并重建索引 |

## 与其他三个项目的关系

本仓库是检索底座。需要 Agent 多引擎编排与 GraphRAG 全局归纳看 Enterprise-RAG-Platform; 需要图文视频同库检索看 Multimodal-RAG; 需要复杂表格识别与取数看 Table-RAG-Competition。

## 许可

本项目采用 [MIT](LICENSE) 许可证。

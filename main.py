# -*- coding: utf-8 -*-
"""
LocalRAG-Pro 主入口

三个子命令:
    python main.py build            -- 从 PDF 构建知识库索引
    python main.py query "问题文本"   -- 基于已有索引做问答
    python main.py benchmark         -- 对切片策略做量化对比

使用示例:
    # 1. 把 PDF 放到 data/pdfs/ 目录, 然后构建索引
    python main.py build

    # 2. 问答 (可开启多轮)
    python main.py query "客户经理被投诉扣多少分"
    python main.py chat                   # 进入交互式多轮对话

    # 3. 切片 benchmark
    python main.py benchmark
"""

import os
import sys
import glob
import argparse
from typing import List, Dict, Any, Set

# 加载 .env
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, module="dashscope")


def _load_config():
    """加载 config.yaml"""
    import yaml
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ============================================================
# 子命令 1: build — PDF/Markdown → 切片 → 页码溯源 → Embedding → FAISS
# ============================================================

def _read_markdown(md_path: str) -> str:
    """
    读取 Markdown 文件为纯文本

    Markdown 没有物理页码概念, 这里直接按 UTF-8 读入原文,
    由调用方把整篇统一标成 page=0 (表示"无页码")。
    """
    with open(md_path, "r", encoding="utf-8-sig") as f:
        return f.read()


def cmd_build(args, cfg):
    """构建知识库索引"""
    from splitter import ChunkManager
    from page_tracker import extract_pdf_with_page_mapping, assign_pages_to_chunks
    from embeddings import get_embedding_provider
    from retriever import KnowledgeBase

    pdf_dir = cfg["paths"]["pdf_dir"]
    vector_dir = cfg["paths"]["vector_dir"]
    chunk_cfg = cfg["splitter"]
    emb_cfg = cfg["embedding"]

    pdf_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), pdf_dir)
    vector_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), vector_dir)
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # 支持 PDF 与 Markdown 两种知识源 (Markdown 无页码)
    pdf_files = sorted(glob.glob(os.path.join(pdf_dir, "*.pdf")))
    md_files = sorted(glob.glob(os.path.join(pdf_dir, "*.md")))

    # 可选: 额外的 Markdown 语料目录 (递归扫描, 用于扩充评估语料)
    wiki_dir = os.path.join(base_dir, cfg["paths"].get("wiki_dir", "data/wiki"))
    wiki_files = sorted(glob.glob(os.path.join(wiki_dir, "**", "*.md"), recursive=True))

    source_files_all = pdf_files + md_files + wiki_files
    if not source_files_all:
        print(f"错误: 未在 {pdf_dir} 找到 PDF 或 Markdown 文件")
        print(f"请把 .pdf 或 .md 放到 {pdf_dir} 目录下, 或者通过 --pdf 指定单个文件")
        return

    # Embedding Provider
    eb_provider = get_embedding_provider(
        provider_name=emb_cfg["provider"],
        model_dir=emb_cfg.get("bge_m3", {}).get("model_dir") or emb_cfg.get("gte_qwen2", {}).get("model_dir"),
    )

    # 切片器
    splitter = ChunkManager(
        strategy=chunk_cfg["strategy"],
        chunk_size=chunk_cfg["chunk_size"],
        chunk_overlap=chunk_cfg["chunk_overlap"],
        min_chunk_len=chunk_cfg.get("min_chunk_len", 50),
    )

    # 处理每个文件, 合并成一个大知识库
    all_chunk_records: List[Dict[str, Any]] = []
    wiki_file_set = set(wiki_files)

    for file_path in source_files_all:
        is_wiki = file_path in wiki_file_set
        if is_wiki:
            rel = os.path.relpath(file_path, wiki_dir).replace("\\", "/")
            file_name = f"wiki/{rel}"
        else:
            file_name = os.path.basename(file_path)
        is_pdf = file_path.lower().endswith(".pdf")
        print(f"\n{'='*60}")
        print(f"处理 {'PDF' if is_pdf else 'Markdown'}: {file_name}")
        print(f"{'='*60}")

        if is_pdf:
            # PDF: 走原有字符级页码溯源链路 (逻辑不变)
            full_text, char_page_mapping = extract_pdf_with_page_mapping(file_path)
        else:
            # Markdown: 直接读原文, 无页码, 全篇统一标 0
            full_text = _read_markdown(file_path)
            char_page_mapping = [0] * len(full_text)

        raw_chunks = splitter.split(full_text)
        chunk_records = assign_pages_to_chunks(raw_chunks, char_page_mapping, full_text)

        # 给每个 chunk 标注来源文件
        for rec in chunk_records:
            rec["source"] = file_name

        all_chunk_records.extend(chunk_records)

        # 打印这个文件的统计 (Markdown 无页码)
        if is_pdf:
            pages_found = [r["page"] for r in chunk_records if r["page"] != -1]
            print(f"  {file_name}: {len(chunk_records)} 个 chunk, 页码 {min(pages_found)}~{max(pages_found)}")
        else:
            print(f"  {file_name}: {len(chunk_records)} 个 chunk, 无页码 (Markdown)")

    print(f"\n{'='*60}")
    print(f"总 chunk 数: {len(all_chunk_records)}")

    # 构建索引
    kb = KnowledgeBase(chunk_records=all_chunk_records, embedding_provider=eb_provider)
    kb.build()
    kb.save(vector_dir)

    print(f"\n索引已构建并保存到 {vector_dir}")
    print(f"现在可以用: python main.py query '你的问题' 进行问答")


# ============================================================
# 子命令 2: query — 加载索引 → Query 改写 → 混合检索 + Rerank → LLM 生成
# ============================================================

def _get_llm_completion(cfg):
    """获取 LLM 调用函数 (兼容 dashscope.Generation)"""
    import dashscope
    from dashscope.api_entities.dashscope_response import GenerationResponse
    from http import HTTPStatus
    dashscope.api_key = os.getenv('DASHSCOPE_API_KEY')

    llm_model = cfg["llm"]["model"]

    def completion(prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        response = dashscope.Generation.call(
            model=llm_model, messages=messages,
            result_format='message', temperature=0,
        )
        if response.status_code != HTTPStatus.OK:
            raise RuntimeError(f"LLM 调用失败: {response.message}")
        return response.output.choices[0].message.content

    return completion


def _build_query_components(cfg):
    """
    一次性构建查询所需的全部组件

    单次 query 时现场构建; 交互式 chat 在首次有效提问时构建一次并复用,
    避免启动时无用加载以及每轮重复加载 Embedding / FAISS / BM25 / Reranker。
    """
    from embeddings import get_embedding_provider
    from retriever import KnowledgeBase, HybridRetriever, LocalReranker
    from query_rewriter import QueryRewriter

    vector_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg["paths"]["vector_dir"])
    if not os.path.exists(os.path.join(vector_dir, "index.faiss")):
        print(f"错误: 未找到索引文件 {vector_dir}/index.faiss")
        print("请先运行: python main.py build")
        return None

    emb_cfg = cfg["embedding"]
    ret_cfg = cfg["retriever"]
    rerank_cfg = cfg["reranker"]
    rewrite_cfg = cfg["query_rewriter"]

    eb_provider = get_embedding_provider(provider_name=emb_cfg["provider"])
    llm_completion = _get_llm_completion(cfg)

    reranker = None
    if rerank_cfg.get("enabled", True):
        reranker = LocalReranker(model_dir=rerank_cfg["model_dir"], top_k=rerank_cfg["top_k"])

    kb = KnowledgeBase.load(vector_dir, eb_provider)
    hybrid = HybridRetriever(
        chunk_contents=kb.chunk_contents,
        faiss_index=kb.faiss_index,
        embedding_provider=eb_provider,
        alpha=ret_cfg["hybrid"]["alpha"],
        fusion=ret_cfg["hybrid"].get("fusion", "weighted"),
    )

    rewriter = None
    if rewrite_cfg.get("enabled", True):
        rewriter = QueryRewriter(model=rewrite_cfg.get("model", "qwen-max"))

    return {
        "embedding_provider": eb_provider,
        "llm_completion": llm_completion,
        "reranker": reranker,
        "kb": kb,
        "hybrid": hybrid,
        "rewriter": rewriter,
    }


def _format_page_label(doc: dict) -> str:
    """把 chunk 的页码区间格式化为引用标签 (跨页显示为 第 5-6 页)"""
    page = doc.get("page", -1)
    if page <= 0:
        return "无页码"
    start = doc.get("page_start", page)
    end = doc.get("page_end", page)
    if start > 0 and end > 0 and end > start:
        return f"第 {start}-{end} 页"
    return f"第 {page} 页"


def cmd_query(query_text: str, cfg, conversation_history: str = "", components=None):
    """基于已有索引执行问答"""
    from embeddings import get_embedding_provider
    from retriever import KnowledgeBase, HybridRetriever, LocalReranker, _generate_multi_queries
    from query_rewriter import QueryRewriter

    vector_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg["paths"]["vector_dir"])
    ret_cfg = cfg["retriever"]
    llm_cfg = cfg["llm"]

    if not os.path.exists(os.path.join(vector_dir, "index.faiss")):
        print(f"错误: 未找到索引文件 {vector_dir}/index.faiss")
        print("请先运行: python main.py build")
        return

    # 组件: 多轮对话时由 cmd_chat 传入复用, 单次查询时现场构建
    if components is None:
        components = _build_query_components(cfg)
        if components is None:
            return

    eb_provider = components["embedding_provider"]
    llm_completion = components["llm_completion"]
    reranker = components["reranker"]
    kb = components["kb"]
    hybrid = components["hybrid"]
    rewriter = components["rewriter"]

    # ---- Query 改写 ----
    final_query = query_text
    detected_type = ""
    rewrite_confidence = 0.0

    if rewriter is not None:
        print(f"\n{'='*60}")
        print("[Query 改写]")
        rewrite_result = rewriter.auto_rewrite_and_execute(
            query_text, conversation_history=conversation_history,
        )
        detected_type = rewrite_result["detected_type"]
        rewrite_confidence = rewrite_result["confidence"]
        rewritten = rewrite_result["rewritten_query"]

        if isinstance(rewritten, list):
            # 多意图: 把所有子问题拼起来检索 (也可以分开检索后合并)
            final_query = " ".join(rewritten)
            print(f"  检测到多意图, 拆分: {rewritten}")
        else:
            final_query = rewritten if rewritten != query_text else query_text

        print(f"  原始问题: {query_text}")
        print(f"  识别类型: {detected_type} (置信度 {rewrite_confidence})")
        print(f"  改写后:   {final_query}")

    # ---- 混合检索 + MultiQuery + Rerank ----
    print(f"\n{'='*60}")
    print("[检索阶段]")

    multi_query_enabled = ret_cfg["multi_query"].get("enabled", True)
    num_queries = ret_cfg["multi_query"].get("num_queries", 3)
    initial_k = ret_cfg.get("initial_k", 10)
    final_k = ret_cfg.get("final_k", 4)

    if multi_query_enabled:
        multi_queries = _generate_multi_queries(final_query, llm_completion, num_queries)
    else:
        multi_queries = [final_query]

    # 合并所有变体的召回
    seen_idxs: Set[int] = set()
    candidates: List[Dict[str, Any]] = []
    for q in multi_queries:
        hits = hybrid.search(q, k=initial_k)
        for hit in hits:
            if hit["idx"] not in seen_idxs:
                seen_idxs.add(hit["idx"])
                doc = kb._idx_to_doc(hit["idx"])
                doc["hybrid_score"] = hit["hybrid_score"]
                candidates.append(doc)

    print(f"  MultiQuery 变体: {multi_queries}")
    print(f"  粗召回合并去重: {len(candidates)} 个")

    # Rerank 精排
    if reranker and candidates:
        docs = reranker.rerank(final_query, candidates, top_k=final_k)
    else:
        # 没 Reranker 就按 hybrid_score 排序取 top
        docs = sorted(candidates, key=lambda d: d.get("hybrid_score", 0), reverse=True)[:final_k]

    print(f"  精排后 {len(docs)} 个:")
    for d in docs:
        preview = d["content"][:50].replace("\n", " ")
        rs = d.get("rerank_score", d.get("hybrid_score", 0))
        page_label = f"page={d['page']}" if d["page"] > 0 else "page=-"
        print(f"    {page_label}, score={rs:.4f} | {preview}...")

    # ---- LLM 生成回答 ----
    print(f"\n{'='*60}")
    print("[回答生成]")

    context_parts = []
    for i, d in enumerate(docs):
        source = d.get("source", "未知")
        page_label = _format_page_label(d)
        context_parts.append(f"资料 {i+1} (来源: {source}, {page_label})\n{d['content']}")
    context = "\n\n".join(context_parts)

    qa_prompt = llm_cfg["qa_prompt"].format(context=context, query=query_text)
    answer = llm_completion(qa_prompt)

    # 汇总来源页码 (取每个 chunk 的代表页; 跨页区间的完整信息见回答中的资料标注)
    source_pages = sorted({d["page"] for d in docs if d.get("page", 0) > 0})
    source_files = sorted({d.get("source", "") for d in docs if d.get("source")})

    print(f"\n{'='*60}")
    print("【最终回答】")
    print(f"{answer}")
    print(f"\n【来源文档】: {', '.join(source_files) if source_files else '未知'}")
    print(f"【来源页码】: {', '.join(str(p) for p in source_pages) if source_pages else '无页码 (Markdown 或未匹配)'}")
    print(f"【Query 类型】: {detected_type} (置信度 {rewrite_confidence:.2f})")
    print(f"{'='*60}")

    return answer


def cmd_chat(args, cfg):
    """交互式多轮对话"""
    print("\n=== LocalRAG-Pro 交互式多轮对话 ===")
    print("输入问题后回车, 输入 quit 或 exit 退出\n")

    conversation_history_lines: List[str] = []
    components = None

    while True:
        try:
            user_input = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("再见")
            break
        if user_input.lower() in ("clear", "清空"):
            conversation_history_lines.clear()
            print("对话历史已清空")
            continue

        # 首次有效提问时构建索引与模型组件, 后续轮次复用
        if components is None:
            components = _build_query_components(cfg)
            if components is None:
                return

        # 用最近几轮对话作为上下文给 QueryRewriter
        recent_history = "\n".join(conversation_history_lines[-10:])
        answer = cmd_query(user_input, cfg, conversation_history=recent_history, components=components)

        # 把本轮对话追加到历史
        conversation_history_lines.append(f"用户: {user_input}")
        conversation_history_lines.append(f"AI: {answer[:200]}{'...' if len(answer) > 200 else ''}")


# ============================================================
# 子命令 3: benchmark — 切片策略量化对比
# ============================================================

def cmd_benchmark(args, cfg):
    """切片策略 Benchmark"""
    from splitter import benchmark_all_strategies

    # 先构建一个测试文本 (如果有 PDF 就用 PDF 内容, 否则用内置 demo)
    pdf_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg["paths"]["pdf_dir"])
    pdf_files = glob.glob(os.path.join(pdf_dir, "*.pdf"))

    if pdf_files:
        from PyPDF2 import PdfReader
        reader = PdfReader(pdf_files[0])
        test_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        print(f"使用 PDF 作为测试文本: {os.path.basename(pdf_files[0])}, {len(test_text)} 字符")
    else:
        test_text = """
第一章 总则
第一条 为规范我行客户经理考核管理, 建立科学的激励约束机制, 特制定本办法.
本办法适用于我行各分行个人金融部客户经理. 考核周期为每年一次, 考核内容包括业绩指标、服务质量、合规经营三个维度.
考核结果分为优秀、良好、合格、不合格四个等级. 优秀占比不超过20%, 不合格占比不低于5%.

第二章 业绩考核
第四条 业绩指标权重占比60%, 主要包括存款日均增量、贷款日均增量、中间业务收入三项.
存款日均增量考核: 以考核年度12月31日存款日均余额与上年度对比计算增量. 每完成100万元增量得2分, 上限30分.
客户经理被投诉的, 投诉一次扣2分, 有效投诉扣5分. 年度内累计投诉3次以上(含3次), 直接考核为不合格.
"""
        print("使用内置 demo 文本作为测试, 请 build 后会自动用 PDF 内容")

    chunk_size = cfg["splitter"]["chunk_size"]
    overlap = cfg["splitter"]["chunk_overlap"]

    print(f"\n{'='*70}")
    print(f"切片策略 Benchmark (chunk_size={chunk_size}, overlap={overlap})")
    print(f"{'='*70}")

    stats = benchmark_all_strategies(test_text, chunk_size=chunk_size, chunk_overlap=overlap)

    print(f"\n{'策略':<18s} {'chunks':>6s} {'avg_len':>9s} {'min_len':>7s} {'max_len':>7s} {'variance':>8s}")
    print("-" * 65)
    for name, s in stats.items():
        if "error" in s:
            print(f"{name:<18s} ERROR: {s['error']}")
        else:
            print(
                f"{name:<18s} {s['chunks']:>6d} {s['avg_len']:>8.1f} "
                f"{s['min_len']:>7d} {s['max_len']:>7d} {s['variance']:>8d}"
            )

    # 打印每种策略的前 2 个 chunk 预览
    print(f"\n{'='*70}")
    print("各策略输出预览 (前 2 个 chunk):")
    print(f"{'='*70}")

    from splitter import STRATEGY_REGISTRY, greedy_split_text
    for name, func in STRATEGY_REGISTRY.items():
        try:
            if name == "greedy":
                ch = func(test_text, chunk_size, overlap, 50)
            elif name == "fixed_length":
                ch = func(test_text, chunk_size, overlap)
            elif name in ("sentence_boundary", "adaptive"):
                ch = func(test_text, chunk_size)
            elif name == "llm":
                ch = func(test_text, chunk_size, None, "qwen-plus")
            elif name == "sliding_window":
                ch = func(test_text, chunk_size, chunk_size - overlap)
            else:
                ch = func(test_text, chunk_size)

            print(f"\n--- {name} ({len(ch)} chunks) ---")
            for c in ch[:2]:
                print(f"  [{len(c):3d} chars] {c[:80].replace(chr(10), ' ')}...")
        except Exception as e:
            print(f"--- {name} ERROR: {e} ---")


# ============================================================
# CLI 入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="LocalRAG-Pro: 本地知识库问答系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # build
    p_build = sub.add_parser("build", help="构建知识库索引 (PDF -> FAISS)")

    # query
    p_query = sub.add_parser("query", help="基于已有索引做问答")
    p_query.add_argument("question", nargs="?", help="要问的问题")

    # chat
    p_chat = sub.add_parser("chat", help="交互式多轮对话")

    # benchmark
    p_bench = sub.add_parser("benchmark", help="切片策略 Benchmark")

    args = parser.parse_args()

    cfg = _load_config()

    if args.command == "build":
        cmd_build(args, cfg)

    elif args.command == "query":
        if not args.question:
            print("错误: query 命令需要一个问题")
            print("用法: python main.py query '客户经理被投诉扣多少分'")
            sys.exit(1)
        cmd_query(args.question, cfg)

    elif args.command == "chat":
        cmd_chat(args, cfg)

    elif args.command == "benchmark":
        cmd_benchmark(args, cfg)


if __name__ == "__main__":
    main()

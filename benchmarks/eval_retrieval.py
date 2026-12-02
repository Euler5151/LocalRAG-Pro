# -*- coding: utf-8 -*-
"""
检索质量评估: Hit@k / MRR / 关键词召回 / 页码命中

用法:
    python benchmarks/eval_retrieval.py
    python benchmarks/eval_retrieval.py --no-multi-query
    python benchmarks/eval_retrieval.py --top-k 3

说明:
    评估只跑检索链路 (MultiQuery -> Hybrid -> Rerank), 不调用 LLM 生成回答,
    因此结果反映"能不能把正确证据召回", 与生成质量分开衡量。
"""
from __future__ import annotations

import argparse
import json
import os
import sys


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _normalize(text: str) -> str:
    """去掉所有空白, 避免 PDF 中的断行与空格影响关键词匹配"""
    return "".join(str(text).split())


def _matched_keywords(content: str, keywords) -> list:
    text = _normalize(content)
    return [kw for kw in keywords if _normalize(kw) in text]


def _page_in_range(doc: dict, expected_pages: set) -> bool:
    """页码命中: 允许 chunk 跨页, 只要期望页落在 page_start..page_end 区间内"""
    start = doc.get("page_start", doc.get("page", -1))
    end = doc.get("page_end", doc.get("page", -1))
    if start <= 0 or end <= 0:
        return False
    return any(start <= p <= end for p in expected_pages)


def _load_qa(path: str) -> list:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="检索质量评估")
    parser.add_argument(
        "--qa",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "qa_eval.jsonl"),
        help="标注问题文件 (jsonl)",
    )
    parser.add_argument("--top-k", type=int, default=None, help="评估截断, 默认取配置 final_k")
    parser.add_argument("--no-multi-query", action="store_true", help="关闭 MultiQuery, 只评估单查询检索")
    parser.add_argument("--fusion", choices=["weighted", "rrf"], default=None, help="覆盖融合方式")
    args = parser.parse_args()

    from main import _load_config, _build_query_components

    cfg = _load_config()
    if args.fusion:
        cfg["retriever"]["hybrid"]["fusion"] = args.fusion
    components = _build_query_components(cfg)
    if components is None:
        return 1

    reranker = components["reranker"]
    if reranker is None:
        print("评估需要启用 reranker, 请检查 config.yaml 的 reranker.enabled")
        return 1

    items = _load_qa(args.qa)
    if not items:
        print(f"标注文件为空: {args.qa}")
        return 1

    ret_cfg = cfg["retriever"]
    top_k = args.top_k or ret_cfg.get("final_k", 5)
    cutoffs = sorted(set([1, 3, top_k]))
    use_mq = ret_cfg.get("multi_query_enabled", True) and not args.no_multi_query
    num_queries = ret_cfg.get("num_queries", 3)
    initial_k = ret_cfg.get("initial_k", 10)

    hit_counts = {c: 0 for c in cutoffs}
    page_hit_counts = {c: 0 for c in cutoffs}
    page_total = 0
    mrr_sum = 0.0
    recall_sum = 0.0
    failures = []

    print(f"评估配置: top_k={top_k}, multi_query={use_mq}, initial_k={initial_k}, 问题数={len(items)}")
    print("=" * 78)

    for item in items:
        docs = components["kb"].hybrid_multi_query_rerank(
            item["question"],
            components["hybrid"],
            reranker,
            components["llm_completion"],
            initial_k=initial_k,
            final_k=top_k,
            multi_query_enabled=use_mq,
            num_queries=num_queries,
        )

        keywords = item.get("keywords", [])
        expected_pages = set(item.get("expected_pages", []))

        first_rank = None
        for rank, doc in enumerate(docs, 1):
            if _matched_keywords(doc.get("content", ""), keywords):
                first_rank = rank
                break

        if first_rank:
            mrr_sum += 1.0 / first_rank

        recall = 0.0
        if expected_pages:
            page_total += 1
        for c in cutoffs:
            subset = docs[:c]
            found = set()
            for doc in subset:
                found.update(_matched_keywords(doc.get("content", ""), keywords))
            if found:
                hit_counts[c] += 1
            if expected_pages and any(_page_in_range(doc, expected_pages) for doc in subset):
                page_hit_counts[c] += 1
            recall = len(found) / len(keywords) if keywords else 0.0
        recall_sum += recall

        flag = "OK" if first_rank and first_rank <= top_k else "MISS"
        print(
            f"{item['id']} {flag} rank={first_rank or '-'} "
            f"kw_recall@{top_k}={recall:.2f} | {item['question']}"
        )
        if flag == "MISS":
            failures.append(item["id"])

    total = len(items)
    print("=" * 78)
    for c in cutoffs:
        print(f"Hit@{c}: {hit_counts[c] / total:.2%} ({hit_counts[c]}/{total})")
    print(f"MRR@{top_k}: {mrr_sum / total:.4f}")
    print(f"关键词召回@{top_k}: {recall_sum / total:.2%}")
    if page_total:
        print(f"页码命中@{top_k} (允许跨页区间): {page_hit_counts[top_k] / page_total:.2%} ({page_total} 条带页码标注)")
    else:
        print(f"页码命中@{top_k}: 不适用 (标注问题无页码)")
    if failures:
        print(f"未命中: {', '.join(failures)}")
    else:
        print("未命中: 无")
    return 0


if __name__ == "__main__":
    sys.exit(main())

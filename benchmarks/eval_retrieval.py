# -*- coding: utf-8 -*-
"""
检索质量评估: Hit@k / MRR / 关键词召回 / 页码命中 / 语义等价 / 比较方向对照

用法:
    python benchmarks/eval_retrieval.py
    python benchmarks/eval_retrieval.py --no-multi-query
    python benchmarks/eval_retrieval.py --top-k 3
    python benchmarks/eval_retrieval.py --qa benchmarks/direction_eval.jsonl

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


def _semantic_match(content: str, item: dict) -> bool:
    """人工等价标注按组判断: 任一组内关键词全部出现即算语义命中"""
    groups = item.get("semantic_keyword_groups")
    if not groups:
        return bool(_matched_keywords(content, item.get("keywords", [])))
    text = _normalize(content)
    return any(all(_normalize(keyword) in text for keyword in group) for group in groups)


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
    semantic_hit_counts = {c: 0 for c in cutoffs}
    semantic_mrr_sum = 0.0
    semantic_items = 0
    direction_results = {}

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
        semantic_rank = None
        has_semantic_groups = bool(item.get("semantic_keyword_groups"))
        if has_semantic_groups:
            semantic_items += 1
        for rank, doc in enumerate(docs, 1):
            content = doc.get("content", "")
            if first_rank is None and _matched_keywords(content, keywords):
                first_rank = rank
            if semantic_rank is None and _semantic_match(content, item):
                semantic_rank = rank
            if first_rank is not None and semantic_rank is not None:
                break

        if first_rank:
            mrr_sum += 1.0 / first_rank
        if semantic_rank:
            semantic_mrr_sum += 1.0 / semantic_rank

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
            if any(_semantic_match(doc.get("content", ""), item) for doc in subset):
                semantic_hit_counts[c] += 1
            if expected_pages and any(_page_in_range(doc, expected_pages) for doc in subset):
                page_hit_counts[c] += 1
            recall = len(found) / len(keywords) if keywords else 0.0
        recall_sum += recall

        flag = "OK" if first_rank and first_rank <= top_k else "MISS"
        semantic_note = f" semantic_rank={semantic_rank or '-'}" if has_semantic_groups else ""
        print(
            f"{item['id']} {flag} rank={first_rank or '-'}{semantic_note} "
            f"kw_recall@{top_k}={recall:.2f} | {item['question']}"
        )
        if item.get("direction_pair"):
            direction_results[item["id"]] = {
                "pair": item["direction_pair"],
                "strict_rank": first_rank,
                "semantic_rank": semantic_rank,
                "top1_idx": docs[0].get("idx") if docs else None,
            }
        if flag == "MISS":
            failures.append(item["id"])

    total = len(items)
    print("=" * 78)
    for c in cutoffs:
        print(f"Hit@{c}: {hit_counts[c] / total:.2%} ({hit_counts[c]}/{total})")
    print(f"MRR@{top_k}: {mrr_sum / total:.4f}")
    if semantic_items:
        for c in cutoffs:
            print(f"语义等价 Hit@{c}: {semantic_hit_counts[c] / total:.2%} ({semantic_hit_counts[c]}/{total})")
        print(f"语义等价 MRR@{top_k}: {semantic_mrr_sum / total:.4f}")
        print(f"人工语义等价标注: {semantic_items} 条, 其余问题沿用严格关键词")
    print(f"关键词召回@{top_k}: {recall_sum / total:.2%}")
    if page_total:
        print(f"页码命中@{top_k} (允许跨页区间): {page_hit_counts[top_k] / page_total:.2%} ({page_total} 条带页码标注)")
    else:
        print(f"页码命中@{top_k}: 不适用 (标注问题无页码)")
    if failures:
        print(f"未命中: {', '.join(failures)}")
    else:
        print("未命中: 无")

    if direction_results:
        pairs = {}
        for item_id, detail in direction_results.items():
            pairs.setdefault(detail["pair"], []).append((item_id, detail))
        pair_rows = []
        for pair, members in pairs.items():
            passed = len(members) == 2 and all(d["semantic_rank"] == 1 for _, d in members)
            pair_rows.append((pair, members, passed))
        passed_count = sum(passed for _, _, passed in pair_rows)
        print(f"比较方向对照: {passed_count}/{len(pair_rows)} 组双向语义 Hit@1")
        for pair, members, passed in pair_rows:
            ids = ",".join(item_id for item_id, _ in members)
            strict_ranks = ",".join(str(d["strict_rank"] or "-") for _, d in members)
            semantic_ranks = ",".join(str(d["semantic_rank"] or "-") for _, d in members)
            same_top1 = len(members) == 2 and members[0][1]["top1_idx"] == members[1][1]["top1_idx"]
            print(
                f"  {pair}: {'PASS' if passed else 'FAIL'} items={ids} "
                f"strict_ranks={strict_ranks} semantic_ranks={semantic_ranks} same_top1={same_top1}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())

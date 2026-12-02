# -*- coding: utf-8 -*-
"""
检索器核心模块

合并了来自 CASE-高效召回 的三种高级检索技术:
1. HybridRetriever  -- BM25 + Vector 加权融合 (解决向量检索漏精确关键词的问题)
2. LocalReranker    -- 本地 BAAI/bge-reranker-large 精排 (粗召回 30-50, 精排 Top-3/5)
3. MultiQuery       -- 用 LLM 生成多个视角的查询变体, 扩大召回面

整合了 page_tracker 的页码溯源: 索引阶段就把 page 写入 metadata, 检索时直接读.

使用方式:
    from retriever import KnowledgeBase, HybridRetriever, LocalReranker
    # 建索引
    kb = KnowledgeBase(chunk_records, embedding_provider)
    kb.build()
    kb.save("data/vectors")

    # 加载 + 检索
    kb = KnowledgeBase.load("data/vectors", embedding_provider)
    retriever = HybridRetriever(kb.chunk_contents, kb.faiss_index, alpha=0.5)
    reranker = LocalReranker()
    docs = kb.hybrid_multi_query_rerank(query, retriever, reranker, llm)
"""

import os
import pickle
import json
from typing import List, Dict, Tuple, Optional, Any, Set

import jieba
import numpy as np
import faiss
from rank_bm25 import BM25Okapi


# ============================================================
# LocalReranker: 本地 BAAI/bge-reranker-large 精排
# ============================================================

class LocalReranker:
    """
    基于 transformers 的本地 Reranker

    默认模型: BAAI/bge-reranker-large
    加载策略: 用户指定路径 → 自动搜索本地常见路径 → HF repo id 自动下载
    """

    DEFAULT_REPO_ID = "BAAI/bge-reranker-large"
    # 本地常见安装路径 (按优先顺序)
    LOCAL_CANDIDATES = [
        r"D:\M\models\BAAI\bge-reranker-large",
        r"D:\models\BAAI\bge-reranker-large",
        "./models/bge-reranker-large",
    ]

    def __init__(self, model_dir: str = None, top_k: int = 5):
        # 三级降级: 显式指定 → 本地常见路径 → HF repo id
        if not model_dir:
            for cand in self.LOCAL_CANDIDATES:
                if os.path.exists(cand):
                    model_dir = cand
                    print(f"[Reranker] 发现本地模型: {cand}")
                    break
        if not model_dir:
            model_dir = self.DEFAULT_REPO_ID  # 触发 HF download

        self.model_dir = model_dir
        self.top_k = top_k

        # HuggingFace 国内镜像
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError:
            raise ImportError("需要安装 torch 和 transformers: pip install torch transformers")

        print(f"[Reranker] 加载模型: {model_dir}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        print(f"[Reranker] 加载完成, 使用设备: {self.device}")

    def rerank(self, query: str, docs: List[Dict[str, Any]], top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        对粗召回结果做精排

        参数:
            query: 原始查询
            docs: 粗召回文档列表, 每项形如 {"content": str, "page": int, ...}
            top_k: 精排后保留数量, None 用 self.top_k

        返回:
            精排后的 docs 列表, 每项新增 "rerank_score" 字段
        """
        if not docs:
            return []

        import torch

        pairs = [[query, d["content"]] for d in docs]

        with torch.no_grad():
            inputs = self.tokenizer(
                pairs, padding=True, truncation=True,
                max_length=512, return_tensors="pt",
            ).to(self.device)
            scores = self.model(**inputs).logits.squeeze(-1).cpu().tolist()

        if isinstance(scores, float):
            scores = [scores]

        scored = list(zip(docs, scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        results = []
        for doc, score in scored:
            enriched = dict(doc)
            enriched["rerank_score"] = score
            results.append(enriched)

        if top_k is None:
            top_k = self.top_k
        return results[:top_k]


# ============================================================
# HybridRetriever: BM25 + Vector 加权融合
# ============================================================

def _tokenize_chinese(text: str) -> List[str]:
    """中文分词, 用于 BM25"""
    return list(jieba.cut(text))


class HybridRetriever:
    """
    混合检索器: BM25 + Vector 加权融合

    BM25 对精确关键词匹配好 (用户搜"投诉扣分", BM25 直接命中),
    Vector 对语义相似好 (用户搜"被投诉会怎样", Vector 能匹配到包含"投诉扣分项"的 chunk).
    两者加权融合, alpha=0.5 表示各占一半权重.
    """

    def __init__(
        self,
        chunk_contents: List[str],
        faiss_index: faiss.IndexFlat,
        embedding_provider: Any,
        alpha: float = 0.5,
        fusion: str = "weighted",
    ):
        """
        参数:
            chunk_contents: 所有 chunk 的纯文本列表 (与 faiss_index 顺序一一对应)
            faiss_index: FAISS 向量索引 (flat L2)
            embedding_provider: 用于 query embedding 的 Provider (来自 embeddings.py)
            alpha: BM25 和 Vector 的融合权重, 0.0 纯 BM25, 1.0 纯 Vector
            fusion: 融合方式, weighted 为加权求和, rrf 为倒数排名融合
        """
        self.chunk_contents = chunk_contents
        self.faiss_index = faiss_index
        self.embedding_provider = embedding_provider
        self.alpha = alpha
        self.fusion = fusion

        # 建 BM25 索引
        tokenized = [_tokenize_chinese(c) for c in chunk_contents]
        self.bm25 = BM25Okapi(tokenized)

        # chunk 内容 → 索引位置, 方便反查
        self.content_to_idx = {c: i for i, c in enumerate(chunk_contents)}

        print(f"[HybridRetriever] 初始化完成, chunks={len(chunk_contents)}, alpha={alpha}, fusion={fusion}")

    def search(self, query: str, k: int = 4) -> List[Dict[str, Any]]:
        """
        执行混合检索

        参数:
            query: 查询文本
            k: 返回前 k 个结果

        返回:
            [{"content": str, "hybrid_score": float, "idx": int}, ...]
            注意: 只带 content, page 需要额外从 KnowledgeBase 里按 idx 取
        """
        # BM25 得分
        bm25_tokens = _tokenize_chinese(query)
        bm25_scores = np.array(self.bm25.get_scores(bm25_tokens))
        if bm25_scores.max() > 0:
            bm25_norm = bm25_scores / bm25_scores.max()
        else:
            bm25_norm = bm25_scores

        # Vector 得分 (L2 距离越小越相似, 转成 [0,1] 的相似度)
        query_vec = np.array([self.embedding_provider.encode(query)]).astype('float32')
        k_vec = min(len(self.chunk_contents), max(k * 5, 20))  # 多召回一些候选
        distances, indices = self.faiss_index.search(query_vec, k_vec)

        vector_scores = np.zeros(len(self.chunk_contents))
        if len(distances) > 0:
            max_dist = distances[0].max() if distances[0].size > 0 else 1.0
            if max_dist > 0:
                for i, idx in enumerate(indices[0]):
                    if idx != -1 and idx < len(self.chunk_contents):
                        vector_scores[idx] = 1.0 - (distances[0][i] / max_dist)

        # 加权融合 或 RRF 融合
        if self.fusion == "rrf":
            hybrid_scores = self._rrf_scores(bm25_scores, distances, indices)
        else:
            hybrid_scores = self.alpha * vector_scores + (1 - self.alpha) * bm25_norm

        # 取 top-k
        top_indices = np.argsort(hybrid_scores)[::-1][:k]

        results = []
        for idx in top_indices:
            results.append({
                "content": self.chunk_contents[idx],
                "hybrid_score": float(hybrid_scores[idx]),
                "idx": int(idx),
            })
        return results

    def _rrf_scores(self, bm25_scores: np.ndarray, distances, indices, rrf_k: int = 60) -> np.ndarray:
        """
        倒数排名融合 (Reciprocal Rank Fusion)

        BM25 与向量各自按名次贡献 1/(k+rank), 避免两路分数量纲不可比。
        alpha 仍用于调节两路权重: vector 权重 alpha, BM25 权重 1-alpha。
        """
        scores = np.zeros(len(self.chunk_contents))

        # BM25 名次 (只统计得分大于 0 的文档)
        bm25_order = np.argsort(bm25_scores)[::-1]
        for rank, idx in enumerate(bm25_order, 1):
            if bm25_scores[idx] <= 0:
                break
            scores[idx] += (1 - self.alpha) / (rrf_k + rank)

        # 向量名次 (L2 距离升序)
        if len(distances) > 0:
            vec_pairs = sorted(
                [(d, i) for d, i in zip(distances[0], indices[0]) if i != -1],
                key=lambda x: x[0],
            )
            for rank, (_, idx) in enumerate(vec_pairs, 1):
                if idx < len(self.chunk_contents):
                    scores[idx] += self.alpha / (rrf_k + rank)

        return scores


# ============================================================
# KnowledgeBase: 统一封装索引构建 / 加载 / 检索
# ============================================================

class KnowledgeBase:
    """
    知识库统一入口

    整合: 索引构建 (chunk + embedding) / 持久化 / 混合检索 + Rerank + MultiQuery
    """

    def __init__(
        self,
        chunk_records: Optional[List[Dict[str, Any]]] = None,
        embedding_provider: Any = None,
    ):
        """
        参数:
            chunk_records: 由 page_tracker 产出的带页码 chunk 列表
                           每项形如 {"content": str, "page": int, "start_index": int}
            embedding_provider: Embedding Provider 实例
        """
        self.chunk_records = chunk_records or []
        self.chunk_contents: List[str] = [r["content"] for r in self.chunk_records]
        self.chunk_pages: List[int] = [r.get("page", -1) for r in self.chunk_records]
        self.embedding_provider = embedding_provider

        self.faiss_index: Optional[faiss.IndexFlat] = None
        self._is_built = False

    # -------------------- 索引构建 --------------------

    def build(self) -> None:
        """对所有 chunk 计算 embedding 并构建 FAISS 索引"""
        if self._is_built:
            print("[KnowledgeBase] 索引已构建, 跳过")
            return

        if not self.chunk_contents:
            raise ValueError("没有 chunk 可以建索引")

        print(f"[KnowledgeBase] 构建索引, chunks={len(self.chunk_contents)}")

        # 分批计算 embedding, 避免单次调用文本过长
        # DashScope text-embedding-v1 单次最多 25 条, 这里取 16 留出余量
        batch_size = 16
        all_vecs = []
        for i in range(0, len(self.chunk_contents), batch_size):
            batch = self.chunk_contents[i:i + batch_size]
            vecs = self.embedding_provider.encode(batch)
            # encode 可能返回 numpy array 或 list
            if isinstance(vecs, np.ndarray):
                vecs = vecs.tolist()
            all_vecs.extend(vecs)
            print(f"  embedding 进度: {min(i + batch_size, len(self.chunk_contents))} / {len(self.chunk_contents)}")

        vecs_arr = np.array(all_vecs).astype('float32')
        dim = vecs_arr.shape[1]
        print(f"[KnowledgeBase] 向量维度: {dim}")

        self.faiss_index = faiss.IndexFlatL2(dim)
        self.faiss_index.add(vecs_arr)
        self._is_built = True
        print("[KnowledgeBase] 索引构建完成")

    # -------------------- 持久化 --------------------

    def save(self, save_dir: str) -> None:
        """保存索引 + chunk_records 到磁盘"""
        os.makedirs(save_dir, exist_ok=True)
        faiss.write_index(self.faiss_index, os.path.join(save_dir, "index.faiss"))
        with open(os.path.join(save_dir, "chunk_records.pkl"), "wb") as f:
            pickle.dump(self.chunk_records, f)
        # 额外保存纯内容列表, 方便 HybridRetriever 构建 BM25
        with open(os.path.join(save_dir, "chunk_contents.pkl"), "wb") as f:
            pickle.dump(self.chunk_contents, f)
        print(f"[KnowledgeBase] 已保存到 {save_dir}")

    @classmethod
    def load(cls, load_dir: str, embedding_provider: Any) -> "KnowledgeBase":
        """从磁盘加载知识库"""
        index_path = os.path.join(load_dir, "index.faiss")
        records_path = os.path.join(load_dir, "chunk_records.pkl")

        if not os.path.exists(index_path):
            raise FileNotFoundError(f"索引文件不存在: {index_path}")

        kb = cls(embedding_provider=embedding_provider)
        kb.faiss_index = faiss.read_index(index_path)
        with open(records_path, "rb") as f:
            kb.chunk_records = pickle.load(f)
        kb.chunk_contents = [r["content"] for r in kb.chunk_records]
        kb.chunk_pages = [r.get("page", -1) for r in kb.chunk_records]
        kb._is_built = True
        print(f"[KnowledgeBase] 从 {load_dir} 加载完成, chunks={len(kb.chunk_contents)}")
        return kb

    # -------------------- 检索 --------------------

    def _idx_to_doc(self, idx: int) -> Dict[str, Any]:
        """把索引位置转成完整的文档 dict"""
        record = self.chunk_records[idx]
        return {
            "content": record["content"],
            "page": record.get("page", -1),
            "page_start": record.get("page_start", record.get("page", -1)),
            "page_end": record.get("page_end", record.get("page", -1)),
            "start_index": record.get("start_index", 0),
            "source": record.get("source", ""),
            "idx": idx,
        }

    def hybrid_multi_query_rerank(
        self,
        query: str,
        hybrid_retriever: HybridRetriever,
        reranker: LocalReranker,
        llm_client: Any,
        initial_k: int = 10,
        final_k: int = 4,
        multi_query_enabled: bool = True,
        num_queries: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        混合检索 + MultiQuery + Rerank 完整流水线

        流程:
        1. MultiQuery: 用 LLM 生成多个查询变体 (可选)
        2. HybridSearch: 每个变体做 BM25+Vector 混合召回, 合并去重
        3. Rerank: 粗召回结果用本地 Reranker 精排, 保留 top-k

        参数:
            query: 原始查询
            hybrid_retriever: HybridRetriever 实例
            reranker: LocalReranker 实例
            llm_client: LLM 客户端 (DashScope generation 的 get_completion)
            initial_k: 粗召回数量 (每个 query 变体的 k)
            final_k: 精排后保留数量
            multi_query_enabled: 是否启用 MultiQuery
            num_queries: 生成的查询变体数量

        返回:
            精排后的完整文档列表 (含 page / rerank_score / hybrid_score)
        """
        # 1. 生成多查询变体
        if multi_query_enabled:
            queries = _generate_multi_queries(query, llm_client, num_queries)
            print(f"[MultiQuery] 查询变体: {queries}")
        else:
            queries = [query]

        # 2. 每个变体做 HybridSearch, 合并去重
        seen_idxs: Set[int] = set()
        candidate_docs: List[Dict[str, Any]] = []

        for q in queries:
            hits = hybrid_retriever.search(q, k=initial_k)
            for hit in hits:
                idx = hit["idx"]
                if idx not in seen_idxs:
                    seen_idxs.add(idx)
                    doc = self._idx_to_doc(idx)
                    doc["hybrid_score"] = hit["hybrid_score"]
                    candidate_docs.append(doc)

        print(f"[检索] 初步召回 {len(candidate_docs)} 个候选文档")

        # 3. Rerank 精排
        reranked = reranker.rerank(query, candidate_docs, top_k=final_k)

        print(f"[Rerank] 精排后保留 {len(reranked)} 个文档, 分数:")
        for d in reranked:
            print(f"  page={d['page']}, rerank_score={d['rerank_score']:.4f}, hybrid={d['hybrid_score']:.4f}, "
                  f"content[:40]={d['content'][:40].replace(chr(10), ' ')}...")

        return reranked


# ============================================================
# MultiQuery 辅助函数
# ============================================================

def _generate_multi_queries(
    query: str,
    llm_client: Any,
    num_queries: int = 3,
) -> List[str]:
    """
    用 LLM 生成多个视角的查询变体

    参数:
        query: 原始查询
        llm_client: 调用接口, 期望存在 .invoke(prompt) 方法 或 callable(prompt)->str
        num_queries: 生成数量

    返回:
        [原始 query, 变体1, 变体2, ...]
    """
    prompt = f"""你是一个 AI 助手, 负责生成多个不同视角的搜索查询.
给定一个用户问题, 生成 {num_queries} 个不同但相关的查询, 以帮助检索更全面的信息.
保持简洁, 每个查询不超过 20 字.

原始问题: {query}

请直接输出 {num_queries} 个查询, 每行一个, 不要编号和其他内容:
"""
    try:
        if callable(llm_client):
            response = llm_client(prompt)
        elif hasattr(llm_client, 'invoke'):
            response = llm_client.invoke(prompt)
        elif hasattr(llm_client, 'chat'):
            # DashScope 兼容接口
            import json as _json
            msgs = [{"role": "user", "content": prompt}]
            resp = llm_client.chat(msgs, temperature=0.7)
            response = resp if isinstance(resp, str) else resp.output.choices[0].message.content
        else:
            return [query]

        queries = [q.strip() for q in str(response).strip().split('\n') if q.strip()]
        return [query] + queries[:num_queries]
    except Exception as e:
        print(f"[MultiQuery] 生成失败: {e}, 退化为单查询")
        return [query]


if __name__ == "__main__":
    # 快速自测 - 如果有索引的话
    test_dirs = [d for d in os.listdir("data/vectors") if os.path.isdir(f"data/vectors/{d}")]
    if not test_dirs:
        print("未找到已构建的索引, 请先运行 main.py build")
    else:
        from embeddings import get_embedding_provider
        eb = get_embedding_provider("dashscope")
        kb = KnowledgeBase.load(os.path.join("data/vectors", test_dirs[0]), eb)
        retriever = HybridRetriever(kb.chunk_contents, kb.faiss_index, eb, alpha=0.5)
        print(f"索引加载成功, chunks={len(kb.chunk_contents)}")

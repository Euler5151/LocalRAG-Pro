# -*- coding: utf-8 -*-
"""
文本切片策略模块

合并了来自两个来源的实现:
1. CASE-切片策略: 固定长度 / 句子边界 / LLM语义 / 滑动窗口 / 自适应 / 智能自适应 (共 6 种 + benchmark)
2. CASE-迪士尼RAG助手: 中文贪心合并 + overlap 携带完整尾部 (默认策略, 对中文制度文档更友好)

使用方式:
    from splitter import ChunkManager
    manager = ChunkManager(strategy="greedy", chunk_size=1000, chunk_overlap=200)
    chunks = manager.split(text)
"""

import re
from typing import List, Callable


# ============================================================
# 实现 1: 中文贪心合并切片 (默认策略, 来自迪士尼 RAG 助手)
# 特点: 按段落/句子边界切分, overlap 携带完整尾部, 避免从句中截断
# ============================================================

def _split_long_paragraph(text: str, chunk_size: int) -> List[str]:
    """长段落按中英文句读边界二次拆分, 单句仍超长才硬切"""
    sentences = [s for s in re.split(r'(?<=[。！？；!?;.])', text) if s.strip()]
    pieces = []
    buf = ""
    for s in sentences:
        if len(buf) + len(s) <= chunk_size:
            buf += s
        else:
            if buf:
                pieces.append(buf)
            while len(s) > chunk_size:  # 单句仍超长, 硬切
                pieces.append(s[:chunk_size])
                s = s[chunk_size:]
            buf = s
    if buf:
        pieces.append(buf)
    return pieces


def greedy_split_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200,
    min_chunk_len: int = 50,
) -> List[str]:
    """
    按段落/句子边界切分文本, 避免从句中截断

    核心逻辑:
    1. 先按换行拆成段落
    2. 超过 chunk_size 的长段落再按句子边界二次拆分
    3. 贪心合并: 尽量装满 chunk_size
    4. 相邻 chunk 携带尾部不超过 overlap 字符的完整段落/句子作为 overlap

    参数:
        text: 待切分文本
        chunk_size: 每个 chunk 的目标字符数
        overlap: chunk 之间的重叠字符数
        min_chunk_len: 低于该长度的 chunk (如文档标题) 不单独成 chunk, 允许超限并入

    返回:
        切分后的文本块列表
    """
    paragraphs = [p.strip() for p in text.split('\n') if p.strip()]
    units = []
    for p in paragraphs:
        if len(p) <= chunk_size:
            units.append(p)
        else:
            units.extend(_split_long_paragraph(p, chunk_size))

    def units_len(us: List[str]) -> int:
        return sum(len(u) for u in us) + max(len(us) - 1, 0)

    chunks = []
    current = []
    for u in units:
        if units_len(current + [u]) <= chunk_size:
            current.append(u)
        elif units_len(current) < min_chunk_len:
            # 当前 chunk 过短 (如文档标题), 允许超出 chunk_size 并入
            current.append(u)
        else:
            chunks.append("\n".join(current))
            # 携带尾部不超过 overlap 字符的完整段落/句子
            carry = []
            for tail in reversed(current):
                if units_len([tail] + carry) <= overlap:
                    carry.insert(0, tail)
                else:
                    break
            current = carry + [u]
    if current:
        chunks.append("\n".join(current))
    return chunks


# ============================================================
# 实现 2: 固定长度切片 (在句子边界切分)
# ============================================================

def fixed_length_chunking(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """固定长度切片 - 尝试在最近的句子结束符切分"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            for i in range(end, max(start, end - 100), -1):
                if text[i] in '.!?。！？':
                    end = i + 1
                    break
        chunk = text[start:end]
        if len(chunk.strip()) > 0:
            chunks.append(chunk.strip())
        start = end - overlap
    return chunks


# ============================================================
# 实现 3: 句子边界切片
# ============================================================

def sentence_boundary_chunking(text: str, max_chunk_size: int = 1000) -> List[str]:
    """基于句子边界的切片"""
    sentences = re.split(r'[.!?。！？\n]+', text)
    chunks = []
    current_chunk = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(current_chunk) + len(sentence) > max_chunk_size and current_chunk:
            chunks.append(current_chunk.strip())
            current_chunk = sentence
        else:
            current_chunk += " " + sentence if current_chunk else sentence
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
    return chunks


# ============================================================
# 实现 4: LLM 语义切片 (需要 LLM API, 默认降级为句子边界)
# ============================================================

def llm_semantic_chunking(text: str, max_chunk_size: int = 1000, llm_client=None, llm_model: str = "qwen-plus") -> List[str]:
    """使用 LLM 进行语义切片

    依赖: 需要传入 llm_client (OpenAI 兼容客户端), 未传入时降级为 sentence_boundary_chunking
    """
    if llm_client is None:
        print("[splitter] 未提供 llm_client, 降级为句子边界切片")
        return sentence_boundary_chunking(text, max_chunk_size)

    import json as _json

    prompt = f"""
请将以下文本按照语义完整性进行切片, 每个切片不超过{max_chunk_size}字符.
要求:
1. 保持语义完整性
2. 在自然的分割点切分
3. 返回 JSON 格式的切片列表

文本内容:
{text}

请返回 JSON 格式的切片列表:
"""
    try:
        response = llm_client.chat.completions.create(
            model=llm_model,
            messages=[
                {"role": "system", "content": "你是一个专业的文本切片助手. 请严格按照 JSON 格式返回结果, 不要添加任何额外的标记."},
                {"role": "user", "content": prompt},
            ],
        )
        result = response.choices[0].message.content
        cleaned = result.strip()
        if cleaned.startswith('```'):
            cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned)
        if cleaned.endswith('```'):
            cleaned = re.sub(r'\s*```$', '', cleaned)
        chunks_data = _json.loads(cleaned)
        if "chunks" in chunks_data:
            return chunks_data["chunks"]
        elif isinstance(chunks_data, list):
            return chunks_data
        return []
    except Exception as e:
        print(f"[splitter] LLM 切片失败: {e}, 降级为句子边界切片")
        return sentence_boundary_chunking(text, max_chunk_size)


# ============================================================
# 实现 5: 滑动窗口切片
# ============================================================

def sliding_window_chunking(text: str, window_size: int = 1000, step_size: int = 500) -> List[str]:
    """滑动窗口切片"""
    chunks = []
    for i in range(0, len(text), step_size):
        chunk = text[i:i + window_size]
        if len(chunk.strip()) > 0:
            chunks.append(chunk.strip())
    return chunks


# ============================================================
# 实现 6: 智能自适应切片
# ============================================================

def adaptive_chunking(text: str, target_size: int = 1000, min_size: int = 200, max_size: int = 1500) -> List[str]:
    """智能自适应切片 - 考虑语义和长度"""
    sentences = re.split(r'[.!?。！？\n]+', text)
    chunks = []
    current_chunk = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if (len(current_chunk) + len(sentence) > max_size and
                len(current_chunk) >= min_size):
            chunks.append(current_chunk.strip())
            current_chunk = sentence
        elif (len(current_chunk) + len(sentence) > target_size and
                len(current_chunk) >= min_size):
            if len(sentence) > target_size * 0.3:
                chunks.append(current_chunk.strip())
                current_chunk = sentence
            else:
                current_chunk += " " + sentence
        else:
            current_chunk += " " + sentence if current_chunk else sentence
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
    return chunks


# ============================================================
# ChunkManager: 统一入口
# ============================================================

STRATEGY_REGISTRY = {
    "greedy": greedy_split_text,
    "fixed_length": fixed_length_chunking,
    "sentence_boundary": sentence_boundary_chunking,
    "llm": llm_semantic_chunking,
    "sliding_window": sliding_window_chunking,
    "adaptive": adaptive_chunking,
}


class ChunkManager:
    """
    文本切片统一管理器

    使用示例:
        manager = ChunkManager(strategy="greedy", chunk_size=1000, chunk_overlap=200)
        chunks = manager.split(text)
    """

    def __init__(
        self,
        strategy: str = "greedy",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        min_chunk_len: int = 50,
        llm_client=None,
        llm_model: str = "qwen-plus",
    ):
        if strategy not in STRATEGY_REGISTRY:
            raise ValueError(
                f"未知切片策略: {strategy}, 可选: {list(STRATEGY_REGISTRY.keys())}"
            )
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_len = min_chunk_len
        self.llm_client = llm_client
        self.llm_model = llm_model
        print(f"[ChunkManager] 策略={strategy}, chunk_size={chunk_size}, overlap={chunk_overlap}")

    def split(self, text: str) -> List[str]:
        """对文本进行切片"""
        func = STRATEGY_REGISTRY[self.strategy]

        # 根据不同策略传参
        if self.strategy == "greedy":
            return func(text, self.chunk_size, self.chunk_overlap, self.min_chunk_len)
        elif self.strategy == "fixed_length":
            return func(text, self.chunk_size, self.chunk_overlap)
        elif self.strategy in ("sentence_boundary", "adaptive"):
            return func(text, self.chunk_size)
        elif self.strategy == "llm":
            return func(text, self.chunk_size, self.llm_client, self.llm_model)
        elif self.strategy == "sliding_window":
            return func(text, self.chunk_size, self.chunk_size - self.chunk_overlap)
        else:
            return func(text, self.chunk_size)


# ============================================================
# Benchmark: 对比 6 种切片策略的统计指标
# ============================================================

def benchmark_all_strategies(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> dict:
    """
    对 6 种切片策略做量化对比, 返回每种策略的统计指标

    返回:
        {
            "greedy":    {"chunks": N, "avg_len": ..., "min_len": ..., "max_len": ..., "variance": ...},
            "fixed_length": {...},
            ...
        }
    """
    results = {}
    for name, func in STRATEGY_REGISTRY.items():
        try:
            if name == "greedy":
                chunks = func(text, chunk_size, chunk_overlap, 50)
            elif name == "fixed_length":
                chunks = func(text, chunk_size, chunk_overlap)
            elif name in ("sentence_boundary", "adaptive"):
                chunks = func(text, chunk_size)
            elif name == "llm":
                # benchmark 时不传 llm_client, 会自动降级为句子边界
                chunks = func(text, chunk_size, None, "qwen-plus")
            elif name == "sliding_window":
                chunks = func(text, chunk_size, chunk_size - chunk_overlap)
            else:
                chunks = func(text, chunk_size)

            if chunks:
                lengths = [len(c) for c in chunks]
                results[name] = {
                    "chunks": len(chunks),
                    "avg_len": sum(lengths) / len(lengths),
                    "min_len": min(lengths),
                    "max_len": max(lengths),
                    "variance": max(lengths) - min(lengths),
                }
            else:
                results[name] = {"chunks": 0, "avg_len": 0, "min_len": 0, "max_len": 0, "variance": 0}
        except Exception as e:
            results[name] = {"error": str(e)}
    return results


if __name__ == "__main__":
    # 快速自测
    test_text = """
    第一章 总则
    第一条 为规范我行客户经理考核管理, 建立科学的激励约束机制, 特制定本办法.

    第二条 本办法适用于我行各分行个人金融部客户经理. 考核周期为每年一次, 考核内容包括业绩指标、服务质量、合规经营三个维度.

    第三条 客户经理考核结果分为优秀、良好、合格、不合格四个等级. 优秀占比不超过20%, 不合格占比不低于5%.

    第二章 业绩考核
    第四条 业绩指标权重占比60%, 主要包括存款日均增量、贷款日均增量、中间业务收入三项.

    第五条 存款日均增量考核: 以考核年度12月31日存款日均余额与上年度对比计算增量. 每完成100万元增量得2分, 上限30分.

    第六条 客户经理被投诉的, 投诉一次扣2分, 有效投诉扣5分. 年度内累计投诉3次以上(含3次), 直接考核为不合格.
    """

    print("=" * 60)
    print("切片策略 Benchmark")
    print("=" * 60)
    stats = benchmark_all_strategies(test_text, chunk_size=200, chunk_overlap=50)
    for name, s in stats.items():
        if "error" in s:
            print(f"{name:<18s} ERROR: {s['error']}")
        else:
            print(
                f"{name:<18s} chunks={s['chunks']:3d}  "
                f"avg={s['avg_len']:6.1f}  min={s['min_len']:4d}  "
                f"max={s['max_len']:4d}  variance={s['variance']:4d}"
            )

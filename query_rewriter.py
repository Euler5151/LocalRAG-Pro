# -*- coding: utf-8 -*-
"""
Query 改写模块

解决的问题: 多轮对话中, 用户的 follow-up query 往往省略了上下文,
直接拿去检索会召回不全或指代丢失. 该模块把口语化依赖上下文的 query 改写成
独立可检索的完整问句.

实现了 5 类 Query 自动识别 + 专用改写策略:
1. 上下文依赖型 - 包含"还有"、"其他"等
2. 对比型       - 包含"哪个"、"比较"、"更"等
3. 模糊指代型   - 包含"它"、"这个"、"都"等
4. 多意图型     - 多个独立问题用顿号或问号分隔
5. 反问型       - 带有反问语气的陈述

使用方式:
    from query_rewriter import QueryRewriter
    rewriter = QueryRewriter()
    result = rewriter.auto_rewrite_and_execute(query, conversation_history)
    print(result["rewritten_query"])
"""

import os
import json
from typing import Any, List, Optional
import warnings

# dashscope 包导入时会触发其内部 Assistants API 的弃用警告, 屏蔽掉
warnings.filterwarnings("ignore", category=DeprecationWarning, module="dashscope")

import dashscope
from http import HTTPStatus
from dashscope.api_entities.dashscope_response import GenerationResponse


# ============================================================
# 底层调用: 统一的 get_completion
# ============================================================

_DASHSCOPE_API_KEY = os.getenv('DASHSCOPE_API_KEY')
if _DASHSCOPE_API_KEY:
    dashscope.api_key = _DASHSCOPE_API_KEY


def _get_completion(prompt: str, model: str = "qwen-max") -> str:
    """封装 DashScope 文本生成调用"""
    messages: List[Any] = [{"role": "user", "content": prompt}]
    response = dashscope.Generation.call(
        model=model,
        messages=messages,
        result_format='message',
        temperature=0,
    )
    if response.status_code != HTTPStatus.OK:
        raise RuntimeError(
            f"DashScope 调用失败: HTTP {response.status_code}, "
            f"code={response.code}, message={response.message}"
        )
    out = response.output
    if out is None or not getattr(out, "choices", None):
        raise RuntimeError(
            f"DashScope 未返回生成内容: code={response.code}, message={response.message}"
        )
    return out.choices[0].message.content


# ============================================================
# QueryRewriter 类
# ============================================================

class QueryRewriter:
    """
    Query 改写器

    提供:
    - 5 种专用改写方法 (上下文依赖 / 对比 / 模糊指代 / 多意图 / 反问)
    - auto_rewrite_query: 自动识别类型 + 改写 + 置信度
    - auto_rewrite_and_execute: 自动识别后调用对应的专用改写方法
    """

    def __init__(self, model: str = "qwen-max"):
        self.model = model

    # -------------------- 5 种专用改写 --------------------

    def rewrite_context_dependent_query(self, current_query: str, conversation_history: str) -> str:
        """上下文依赖型: 把口语化 follow-up 改写成完整独立问题"""
        instruction = """
你是一个智能的查询优化助手. 请分析用户的当前问题以及前序对话历史, 判断当前问题是否依赖于上下文.
如果依赖, 请将当前问题改写成一个独立的、包含所有必要上下文信息的完整问题.
如果不依赖, 直接返回原问题.
"""
        prompt = f"""### 指令 ###
{instruction}

### 对话历史 ###
{conversation_history}

### 当前问题 ###
{current_query}

### 改写后的问题 ###
"""
        return _get_completion(prompt, self.model)

    def rewrite_comparative_query(self, query: str, context_info: str) -> str:
        """对比型: 把模糊对比改写成明确对比对象的检索 query"""
        instruction = """
你是一个查询分析专家. 请分析用户的输入和相关的对话上下文, 识别出问题中需要进行比较的多个对象.
然后, 将原始问题改写成一个更明确、更适合在知识库中检索的对比性查询.
"""
        prompt = f"""### 指令 ###
{instruction}

### 对话历史/上下文信息 ###
{context_info}

### 原始问题 ###
{query}

### 改写后的查询 ###
"""
        return _get_completion(prompt, self.model)

    def rewrite_ambiguous_reference_query(self, current_query: str, conversation_history: str) -> str:
        """模糊指代型: 把"它"/"这个"/"都"替换成明确对象"""
        instruction = """
你是一个消除语言歧义的专家. 请分析用户的当前问题和对话历史, 找出问题中 "都"、"它"、"这个" 等模糊指代词具体指向的对象.
然后, 将这些指代词替换为明确的对象名称, 生成一个清晰、无歧义的新问题.
"""
        prompt = f"""### 指令 ###
{instruction}

### 对话历史 ###
{conversation_history}

### 当前问题 ###
{current_query}

### 改写后的问题 ###
"""
        return _get_completion(prompt, self.model)

    def rewrite_multi_intent_query(self, query: str) -> List[str]:
        """多意图型: 把一个复合 query 拆成多个独立可检索的小 query (JSON 数组)"""
        instruction = """
你是一个任务分解机器人. 请将用户的复杂问题分解成多个独立的、可以单独回答的简单问题. 以 JSON 数组格式输出.
"""
        prompt = f"""### 指令 ###
{instruction}

### 原始问题 ###
{query}

### 分解后的问题列表 ###
请以 JSON 数组格式输出, 例如: ["问题1", "问题2", "问题3"]
"""
        response = _get_completion(prompt, self.model)
        try:
            return json.loads(response)
        except Exception:
            return [response]

    def rewrite_rhetorical_query(self, current_query: str, conversation_history: str) -> str:
        """反问型: 把带情绪的反问改写成中立可检索的问句"""
        instruction = """
你是一个沟通理解大师. 请分析用户的反问或带有情绪的陈述, 识别其背后真实的意图和问题.
然后, 将这个反问改写成一个中立、客观、可以直接用于知识库检索的问题.
"""
        prompt = f"""### 指令 ###
{instruction}

### 对话历史 ###
{conversation_history}

### 当前问题 ###
{current_query}

### 改写后的问题 ###
"""
        return _get_completion(prompt, self.model)

    # -------------------- 自动识别 + 路由 --------------------

    def auto_rewrite_query(
        self,
        query: str,
        conversation_history: str = "",
        context_info: str = "",
    ) -> dict:
        """
        自动识别 Query 类型并改写

        返回:
            {
                "query_type": "上下文依赖型 | 对比型 | ...",
                "rewritten_query": "改写后的问题",
                "confidence": 0.0 ~ 1.0
            }
        """
        instruction = """
你是一个智能的查询分析专家. 请分析用户的查询, 识别其属于以下哪种类型:
1. 上下文依赖型 - 包含"还有"、"其他"等需要上下文理解的词汇
2. 对比型 - 包含"哪个"、"比较"、"更"、"哪个更好"、"哪个更"等比较词汇
3. 模糊指代型 - 包含"它"、"他们"、"都"、"这个"等指代词
4. 多意图型 - 包含多个独立问题, 用"、"或"？"分隔
5. 反问型 - 包含"不会"、"难道"等反问语气
说明: 如果同时存在多意图型、模糊指代型, 优先级为多意图型>模糊指代型

请返回 JSON 格式的结果:
{
    "query_type": "查询类型",
    "rewritten_query": "改写后的查询",
    "confidence": "置信度(0-1)"
}
"""
        prompt = f"""### 指令 ###
{instruction}

### 对话历史 ###
{conversation_history}

### 上下文信息 ###
{context_info}

### 原始查询 ###
{query}

### 分析结果 ###
"""
        response = _get_completion(prompt, self.model)
        try:
            return json.loads(response)
        except Exception:
            return {
                "query_type": "未知类型",
                "rewritten_query": query,
                "confidence": 0.5,
            }

    def auto_rewrite_and_execute(
        self,
        query: str,
        conversation_history: str = "",
        context_info: str = "",
    ) -> dict:
        """
        自动识别 Query 类型 + 调用对应的专用改写方法

        返回:
            {
                "original_query": "...",
                "detected_type": "...",
                "confidence": 0.85,
                "rewritten_query": "最终改写结果 (可能是 list, 多意图型)",
                "auto_rewrite_result": {...}   # auto_rewrite_query 原始输出
            }
        """
        result = self.auto_rewrite_query(query, conversation_history, context_info)
        query_type = result.get("query_type", "")

        if "上下文依赖" in query_type:
            final_result = self.rewrite_context_dependent_query(query, conversation_history)
        elif "对比" in query_type:
            final_result = self.rewrite_comparative_query(query, context_info or conversation_history)
        elif "模糊指代" in query_type:
            final_result = self.rewrite_ambiguous_reference_query(query, conversation_history)
        elif "多意图" in query_type:
            final_result = self.rewrite_multi_intent_query(query)
        elif "反问" in query_type:
            final_result = self.rewrite_rhetorical_query(query, conversation_history)
        else:
            final_result = result.get("rewritten_query", query)

        return {
            "original_query": query,
            "detected_type": query_type,
            "confidence": result.get("confidence", 0.5),
            "rewritten_query": final_result,
            "auto_rewrite_result": result,
        }


if __name__ == "__main__":
    # 快速自测 (和原 CASE 保持一致)
    rewriter = QueryRewriter()

    # 上下文依赖型
    hist = """
用户: "我想了解一下上海迪士尼乐园的最新项目."
AI: "上海迪士尼乐园最新推出了'疯狂动物城'主题园区, 这里有朱迪警官和尼克狐的互动体验."
"""
    r = rewriter.auto_rewrite_and_execute("还有其他设施吗？", conversation_history=hist)
    print(f"[上下文依赖] type={r['detected_type']}, rewritten={r['rewritten_query']}")

    # 多意图型
    r = rewriter.auto_rewrite_and_execute("门票多少钱？需要提前预约吗？停车费怎么收？")
    print(f"[多意图] type={r['detected_type']}, rewritten={r['rewritten_query']}")

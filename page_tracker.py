# -*- coding: utf-8 -*-
"""
页码溯源模块

解决的问题: overlap 切片导致页码错位 — 同一个字符可能在多个 chunk 里,
简单的"chunk 起始字符所在页"在 overlap 场景下不准.

核心思路 (来自 CASE-ChatPDF-Faiss):
1. PDF 逐页 extract_text, 同时为每个字符记录它来自哪一页
   → 得到 [char_page_mapping], 长度 = 原文总字符数, 每个元素是页码
2. 切片器 add_start_index=True, 每个 chunk 的 metadata 里有 start_index
3. 对每个 chunk, 取 char_page_mapping[start_index : start_index + len(chunk)]
   覆盖到的页码列表, 取众数作为该 chunk 的真实来源页

使用方式:
    from page_tracker import extract_pdf_with_page_mapping, assign_pages_to_chunks
    text, mapping = extract_pdf_with_page_mapping("path/to/file.pdf")
    chunks = assign_pages_to_chunks(chunks, char_page_mapping, text)
    # 每个 chunk 带上 .metadata["page"]
"""

import os
from typing import List, Tuple, Dict, Any


# ============================================================
# 第一步: 从 PDF 逐页提取文本 + 字符级页码映射
# ============================================================

def extract_pdf_with_page_mapping(pdf_path: str) -> Tuple[str, List[int]]:
    """
    从 PDF 中提取文本, 同时为每个字符记录它来自哪一页

    参数:
        pdf_path: PDF 文件路径

    返回:
        (full_text, char_page_mapping)
        - full_text: 拼接后的完整文本
        - char_page_mapping: 长度与 full_text 一致的列表, char_page_mapping[i]
          表示 full_text 第 i 个字符来自 PDF 的第几页 (1-based)
    """
    from PyPDF2 import PdfReader

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF 文件不存在: {pdf_path}")

    reader = PdfReader(pdf_path)
    full_text = ""
    char_page_mapping: List[int] = []

    for page_number, page in enumerate(reader.pages, start=1):
        extracted_text = page.extract_text()
        if extracted_text:
            full_text += extracted_text
            # 当前页每个字符都记页码 = page_number
            char_page_mapping.extend([page_number] * len(extracted_text))
        else:
            # 某些页可能是纯图片, 跳过
            print(f"[page_tracker] 第 {page_number} 页无文本内容, 跳过")

    if not full_text:
        raise ValueError("PDF 未提取到任何文本, 可能是纯图片 PDF")

    print(f"[page_tracker] PDF 解析完成, 共 {len(reader.pages)} 页, {len(full_text)} 字符")
    return full_text, char_page_mapping


# ============================================================
# 第二步: 给每个 chunk 分配真实页码 (众数法)
# ============================================================

def _normalize_spaces(text: str) -> str:
    """
    规范化空白: 把所有连续空白 (空格/制表符/换行) 压缩成单个空格
    用于解决 PyPDF2 原始文本和 splitter strip 后文本之间的空白差异
    """
    import re as _re
    return _re.sub(r'\s+', ' ', text).strip()


def assign_pages_to_chunks(
    chunks: List[str],
    char_page_mapping: List[int],
    full_text: str,
) -> List[Dict[str, Any]]:
    """
    根据 char_page_mapping 给每个 chunk 分配真实页码

    匹配策略 (逐级降级):
    1. 原样匹配: full_text.find(chunk)
    2. 前缀匹配: full_text.find(chunk[:80])
    3. 规范化匹配: 把 full_text 和 chunk 的空白都压缩, 在规范化版本里找到相对位置, 再映射回原始位置

    页码分配: 取 char_page_mapping[start_idx : start_idx + chunk_len] 覆盖到的页码列表, 统计众数

    参数:
        chunks: 文本块列表 (由 splitter 产出)
        char_page_mapping: 字符级页码映射 (由 extract_pdf_with_page_mapping 产出)
        full_text: 完整原文

    返回:
        list of {"content": str, "page": int, "start_index": int}
    """
    import re as _re

    results: List[Dict[str, Any]] = []

    # 预处理 full_text: 同时建一份 "规范化空白" 版本 + 位置映射表
    # 规范化后的第 i 个字符对应原始 full_text 的 orig_to_norm[i] 位置
    # 这样在规范化版本里找到匹配后, 可以反推原始位置
    norm_text = _normalize_spaces(full_text)
    # 手动映射: 遍历原始 full_text 的每个字符, 非空白则记录其在 norm_text 里的位置
    orig_to_norm: List[int] = []  # orig_to_norm[orig_idx] = norm_idx, 空白字符也占位但 norm_idx 跳过
    norm_idx = 0
    for ch in full_text:
        if ch.isspace():
            # 原始空白字符映射到最近的非空白位置
            orig_to_norm.append(norm_idx)
        else:
            orig_to_norm.append(norm_idx)
            norm_idx += 1
    # 补齐末尾
    while len(orig_to_norm) < len(full_text):
        orig_to_norm.append(norm_idx)

    for chunk in chunks:
        start_idx = -1

        # 策略 1: 原样匹配
        start_idx = full_text.find(chunk)

        # 策略 2: 前缀匹配 (chunk 前 80 字符)
        if start_idx == -1:
            needle = chunk[:80] if len(chunk) >= 80 else chunk
            start_idx = full_text.find(needle)

        # 策略 3: 规范化匹配
        if start_idx == -1:
            norm_chunk = _normalize_spaces(chunk)
            norm_start = norm_text.find(norm_chunk)
            if norm_start != -1:
                # 在 norm_text 里找到了, 反推原始 full_text 的位置
                # 从 orig_to_norm 中找第一个 orig_idx 使得 orig_to_norm[orig_idx] >= norm_start
                for orig_idx, mapped in enumerate(orig_to_norm):
                    if mapped >= norm_start:
                        start_idx = orig_idx
                        break

        if start_idx == -1:
            results.append({
                "content": chunk,
                "page": -1,
                "page_start": -1,
                "page_end": -1,
                "start_index": 0,
            })
            continue

        # 计算结束位置: 优先用原样 chunk 长度, 如果是规范化匹配则用 norm_chunk 反推
        end_idx = start_idx + len(chunk)
        if end_idx > len(char_page_mapping):
            end_idx = len(char_page_mapping)

        # 防止越界
        if end_idx > len(char_page_mapping):
            end_idx = len(char_page_mapping)

        # 取这段覆盖的页码列表, 统计众数
        covered_pages = char_page_mapping[start_idx:end_idx]
        page_counts: Dict[int, int] = {}
        for p in covered_pages:
            page_counts[p] = page_counts.get(p, 0) + 1
        most_common_page = max(page_counts, key=lambda p: page_counts[p])

        results.append({
            "content": chunk,
            "page": most_common_page,
            # 记录 chunk 覆盖的页码区间: 跨页 chunk 引用时显示为 "第 5-6 页"
            "page_start": min(covered_pages) if covered_pages else most_common_page,
            "page_end": max(covered_pages) if covered_pages else most_common_page,
            "start_index": start_idx,
        })

    # 统计结果
    pages_found = [r["page"] for r in results if r["page"] != -1]
    print(f"[page_tracker] {len(chunks)} 个 chunk, 成功分配页码: {len(pages_found)}, 未分配: {len(chunks) - len(pages_found)}")
    if pages_found:
        print(f"[page_tracker] 页码覆盖范围: 第 {min(pages_found)} 页 ~ 第 {max(pages_found)} 页")

    return results


# ============================================================
# 组合函数: 一键 PDF -> 带页码 chunk
# ============================================================

def pdf_to_chunks_with_pages(
    pdf_path: str,
    splitter: Any,  # ChunkManager 实例
) -> Tuple[List[Dict[str, Any]], str, List[int]]:
    """
    从 PDF 到带页码 chunk 的一站式封装

    参数:
        pdf_path: PDF 文件路径
        splitter: ChunkManager 实例 (来自 splitter.py)

    返回:
        (chunk_records, full_text, char_page_mapping)
        - chunk_records: [{"content", "page", "start_index"}, ...]
        - full_text: 完整原文 (调试用)
        - char_page_mapping: 字符级页码映射 (调试用)
    """
    full_text, char_page_mapping = extract_pdf_with_page_mapping(pdf_path)
    raw_chunks = splitter.split(full_text)
    chunk_records = assign_pages_to_chunks(raw_chunks, char_page_mapping, full_text)
    return chunk_records, full_text, char_page_mapping


if __name__ == "__main__":
    # 快速自测 - 如果有测试 PDF 的话
    import glob

    test_pdfs = glob.glob(r"data/pdfs/*.pdf")
    if test_pdfs:
        from splitter import ChunkManager
        pdf = test_pdfs[0]
        print(f"测试文件: {pdf}")
        manager = ChunkManager(strategy="greedy", chunk_size=1000, chunk_overlap=200)
        records, text, mapping = pdf_to_chunks_with_pages(pdf, manager)
        for i, r in enumerate(records[:3]):
            print(f"  Chunk {i}: page={r['page']}, start_index={r['start_index']}, content[:60]={r['content'][:60]}...")
    else:
        print("未找到测试 PDF, 请把 PDF 放到 data/pdfs/ 目录下")

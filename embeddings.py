# -*- coding: utf-8 -*-
"""
Embedding 封装模块

支持三种 Backend 可切换:
1. DashScope (text-embedding-v1)    -- 在线 API, 默认
2. BGE-M3 (BGEM3FlagModel)          -- 本地模型, 支持 dense/lexical/multi-vector 三种
3. GTE-Qwen2 (SentenceTransformer)  -- 本地模型, 支持 query/passage prompt 区分

使用方式:
    from embeddings import get_embedding_provider
    provider = get_embedding_provider(provider_name="dashscope")
    vec = provider.encode("你好")
"""

import os
from typing import List, Union
import numpy as np


class BaseEmbeddingProvider:
    """Embedding Provider 基类"""

    name: str = "base"

    def encode(self, text: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        raise NotImplementedError

    def encode_batch(self, texts: List[str]) -> List[List[float]]:
        """批量编码, 默认循环调用 encode"""
        results = []
        for t in texts:
            r = self.encode(t)
            results.append(r if isinstance(r, list) else list(r))
        return results


class DashScopeProvider(BaseEmbeddingProvider):
    """
    百炼 DashScope Embedding (在线 API)

    默认模型: text-embedding-v1 (1536 维)
    备选模型: text-embedding-v2 (1536 维), text-embedding-v3 (1024 维)
    """

    name = "dashscope"

    def __init__(self, model: str = "text-embedding-v1", api_key: str = None):
        self.model = model
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        if not self.api_key:
            raise ValueError("DashScope Embedding 需要 DASHSCOPE_API_KEY 环境变量")

        import dashscope
        dashscope.api_key = self.api_key
        self._ds = dashscope
        print(f"[Embedding] DashScope 初始化, model={model}")

    def encode(self, text: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        """编码单个或多个文本"""
        if isinstance(text, str):
            text_list = [text]
            single = True
        else:
            text_list = text
            single = False

        resp = self._ds.TextEmbedding.call(
            model=self.model,
            input=text_list,
        )
        if resp.status_code != 200:
            raise Exception(f"DashScope Embedding 失败: {resp.code} - {resp.message}")

        embeddings = [item["embedding"] for item in resp.output["embeddings"]]
        return embeddings[0] if single else embeddings


class BGEM3Provider(BaseEmbeddingProvider):
    """
    BGE-M3 本地 Embedding

    使用 FlagEmbedding 加载, 支持:
    - dense_vecs: 稠密向量 (主要用)
    - lexical_weights: 词法权重 (BM25 增强)
    - multi_vecs: ColBERT 多向量 (可选)

    模型不存在时自动从 HuggingFace 下载 (需要 pip install huggingface_hub)
    """

    name = "bge-m3"
    DEFAULT_REPO_ID = "BAAI/bge-m3"

    def __init__(self, model_dir: str = None, use_fp16: bool = True):
        import os as _os
        # 留空 → 自动下载
        if not model_dir:
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            try:
                from huggingface_hub import snapshot_download
                model_dir = snapshot_download(self.DEFAULT_REPO_ID)
                print(f"[Embedding] BGE-M3 自动下载到: {model_dir}")
            except Exception as e:
                raise RuntimeError(
                    f"BGE-M3 模型不在本地且下载失败 ({e}). "
                    f"请手动下载或设置 model_dir 指向本地路径."
                )

        from FlagEmbedding import BGEM3FlagModel
        self._model = BGEM3FlagModel(model_dir, use_fp16=use_fp16)
        print(f"[Embedding] BGE-M3 初始化, dir={model_dir}, use_fp16={use_fp16}")

    def encode(self, text: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        if isinstance(text, str):
            texts = [text]
            single = True
        else:
            texts = text
            single = False

        result = self._model.encode(texts, batch_size=12, max_length=8192)
        vecs = result['dense_vecs']

        # BGEM3FlagModel 返回的是 numpy array 或 list, 统一转成原生 list
        if isinstance(vecs, np.ndarray):
            vecs = vecs.tolist()

        if single:
            return vecs[0] if isinstance(vecs, list) and isinstance(vecs[0], list) else vecs
        return vecs


class GTEQwen2Provider(BaseEmbeddingProvider):
    """
    GTE-Qwen2 本地 Embedding

    使用 SentenceTransformer 加载, 双向注意力, 需 trust_remote_code=True
    默认 8192 长度, 支持 query/passage prompt 区分
    模型不存在时自动从 HuggingFace 下载
    """

    name = "gte-qwen2"
    DEFAULT_REPO_ID = "iic/gte_Qwen2-1.5B-instruct"

    def __init__(self, model_dir: str = None):
        # 留空 → 直接用 repo id (SentenceTransformer 自动下载)
        if not model_dir:
            model_dir = self.DEFAULT_REPO_ID
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        self.model_dir = model_dir

        import sentence_transformers
        self._model = sentence_transformers.SentenceTransformer(
            self.model_dir, trust_remote_code=True
        )
        self._model.max_seq_length = 8192
        print(f"[Embedding] GTE-Qwen2 初始化, dir={self.model_dir}")

    def encode(self, text: Union[str, List[str]], prompt_name: str = None) -> Union[List[float], List[List[float]]]:
        """
        编码文本

        参数:
            text: 文本或文本列表
            prompt_name: 可选, "query" 或 None. GTE-Qwen2 推荐对查询用 query prompt
        """
        kwargs = {}
        if prompt_name:
            kwargs["prompt_name"] = prompt_name

        vecs = self._model.encode(text, **kwargs)

        if isinstance(vecs, np.ndarray):
            vecs = vecs.tolist()

        return vecs


# ============================================================
# 工厂函数
# ============================================================

def get_embedding_provider(
    provider_name: str = "dashscope",
    model_dir: str = None,
    api_key: str = None,
) -> BaseEmbeddingProvider:
    """
    根据名称获取 Embedding Provider

    参数:
        provider_name: "dashscope" | "bge-m3" | "gte-qwen2"
        model_dir: 本地模型目录 (bge-m3 / gte-qwen2 需要)
        api_key: DashScope API Key (dashscope 需要)

    返回:
        对应 Provider 实例
    """
    provider_name = provider_name.lower()

    if provider_name == "dashscope":
        return DashScopeProvider(api_key=api_key)
    elif provider_name in ("bge-m3", "bge_m3", "bgem3"):
        return BGEM3Provider(model_dir=model_dir)
    elif provider_name in ("gte-qwen2", "gte_qwen2", "gteqwen2"):
        return GTEQwen2Provider(model_dir=model_dir)
    else:
        raise ValueError(f"未知 Embedding Provider: {provider_name}, 可选: dashscope | bge-m3 | gte-qwen2")


if __name__ == "__main__":
    # 快速自测
    print("=" * 60)
    print("Embedding Provider 自测")
    print("=" * 60)

    # 测试 DashScope (需要 API Key)
    try:
        ds = DashScopeProvider()
        v = ds.encode("你好世界")
        print(f"DashScope OK, dim={len(v)}, vec[:5]={v[:5]}")
    except Exception as e:
        print(f"DashScope 跳过: {e}")

    # 测试 BGE-M3 (需要本地模型)
    try:
        bge = BGEM3Provider()
        v = bge.encode("你好世界")
        print(f"BGE-M3 OK, dim={len(v)}, vec[:5]={v[:5]}")
    except Exception as e:
        print(f"BGE-M3 跳过: {e}")

    # 测试 GTE-Qwen2 (需要本地模型)
    try:
        gte = GTEQwen2Provider()
        v = gte.encode("你好世界")
        print(f"GTE-Qwen2 OK, dim={len(v)}, vec[:5]={v[:5]}")
    except Exception as e:
        print(f"GTE-Qwen2 跳过: {e}")

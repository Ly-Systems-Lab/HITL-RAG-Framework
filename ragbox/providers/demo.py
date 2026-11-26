"""确定性哈希嵌入器 —— 离线 demo / 验收用。

它不是「好」的嵌入，它是**可复现**的嵌入：

  · 纯 `sha1`，**不用** Python 的 `hash()`（后者跨进程加盐 ⇒ 「逐字节相同」立不住）；
  · 分词与 BM25 同源（`store.tokenize`）⇒ 向量路与词法路看的是同一批 token；
  · L2 归一化 ⇒ 点积即余弦（与 `VectorIndex` 的约定一致）。

⚠️ 512 维是 demo 的取值，不是通用最优。换语料/换用途要**重新标定** `--min-sim`
（相似度的绝对值随 embedder 变，这是本项目的老口径）。
"""

from __future__ import annotations

import hashlib

from .base import Embedder, ProviderInfo

DIM = 512


class HashEmbedder(Embedder):
    def __init__(self, spec: str = "demo:hash"):
        self.info = ProviderInfo(
            spec=spec,
            kind="embed",
            model="hash",
            dim=DIM,
            normalized=True,
            extra={"note": "sha1 分词哈希；零网络、零 key；维度固定"},
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        # 延迟导入：provider 包在 `store` 之上会绕成环，这里只在调用时取。
        from ..store import tokenize

        out: list[list[float]] = []
        for t in texts:
            v = [0.0] * DIM
            for tok in tokenize(t):
                h = int.from_bytes(
                    hashlib.sha1(tok.encode("utf-8")).digest()[:8], "big")
                v[h % DIM] += 1.0 if (h >> 63) & 1 == 0 else -1.0
            norm = sum(x * x for x in v) ** 0.5
            if norm:
                v = [x / norm for x in v]
            out.append(v)
        return out
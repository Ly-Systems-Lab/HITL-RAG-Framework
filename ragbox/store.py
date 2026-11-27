"""索引：一路向量、一路 BM25。

刻意不用 chroma / faiss：
  · 几千个 chunk 上 numpy 暴力余弦是瞬时的；
  · 更要紧的是——黑盒组件越多，能看见的就越少。这里每个分数都能追到原始向量。
BM25 用 CJK 二元组做分词，零依赖（语料里没有需要精确分词的场景）。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .ingest import Chunk

_WORD = re.compile(r"[A-Za-z0-9_]+")
_CJK = re.compile(r"[一-鿿]+")


def tokenize(s: str) -> list[str]:
    """英文按词、中文按二元组。二元组比单字精确，也不需要 jieba。"""
    s = s.lower()
    toks = _WORD.findall(s)
    for run in _CJK.findall(s):
        if len(run) == 1:
            toks.append(run)
        else:
            toks.extend(run[i:i + 2] for i in range(len(run) - 1))
    return toks


# ============================ 向量 ============================

def normalize_rows(v: np.ndarray) -> np.ndarray:
    """每行归一化到单位长度（零向量按范数 1 处理）。

    🚩 **全库唯一的归一化实现** —— 不许在别处再写一遍。理由见 `VectorIndex.assemble`：
    增量重建要求「复用行」与「新嵌行」走**字面同一个函数**，否则「逐字节相同」立不住。
    """
    v = np.asarray(v, dtype=np.float32)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return v / norms                      # 预归一化 ⇒ 点积即余弦


def fingerprint_of(chunks: list[Chunk], embed_spec: str, dim: int) -> str:
    """只吃 chunks、**不吃向量** ⇒ 切完块就能算出「将要建的那个索引」的指纹。

    ⚠️ **正因为它不含向量**，增量重建的验收判据**不能只比指纹**
    —— 向量全变了指纹也不会变（`eval/reindex-prereg-2026-10-09.md` §1）。
    """
    h = hashlib.sha1()
    h.update(embed_spec.encode())
    h.update(str(dim).encode())
    for c in chunks:
        h.update(c.chunk_id.encode())
        h.update(c.text_sha1.encode())
    return h.hexdigest()[:12]


class VectorIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embed_spec: str, dim: int):
        self.chunks = chunks
        self.embed_spec = embed_spec
        self.dim = dim
        self.mat = normalize_rows(vectors)   # 预归一化 ⇒ 点积即余弦

    @classmethod
    def assemble(cls, chunks: list[Chunk], mat: np.ndarray,
                 embed_spec: str, dim: int) -> "VectorIndex":
        """用**已归一化**的矩阵直接装配 —— **不再归一化**。

        增量重建专用。复用行是从旧索引**逐字节读回来的**，而它已经归一化过一次了；
        再除一次范数就会变位（`||mat_i|| ≈ 1` 但 float32 下**不精确等于 1**）
        ⇒ 与全量重建对不上，而**指纹看不出来**（指纹不含向量）。
        见 `eval/reindex-prereg-2026-10-09.md` §2.2。
        """
        self = cls.__new__(cls)
        self.chunks = chunks
        self.embed_spec = embed_spec
        self.dim = dim
        self.mat = np.asarray(mat, dtype=np.float32)
        return self

    def search(self, qvec: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
        q = np.asarray(qvec, dtype=np.float32).ravel()
        q = q / (np.linalg.norm(q) or 1.0)
        sims = self.mat @ q
        k = min(k, len(sims))
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [(int(i), float(sims[i])) for i in idx]

    def fingerprint(self) -> str:
        return fingerprint_of(self.chunks, self.embed_spec, self.dim)

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "vectors.npy", self.mat)
        meta = {
            "embed_spec": self.embed_spec,
            "dim": self.dim,
            "fingerprint": self.fingerprint(),
            # embed_text 必须一起存。曾经把它剔掉、load 时用 text 顶替，
            # 结果是 BM25 从磁盘回来后就看不到标题路径了 —— 一个"看起来完全正常"
            # 的 bug（评测不报错，只是名次悄悄变差）。别再把这一项优化掉。
            "chunks": [asdict(c) for c in self.chunks],
        }
        (out_dir / "chunks.json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, in_dir: Path) -> "VectorIndex":
        """**盘上那份就是真相** —— 读回来是怎么样就是怎么样，**不再归一化**。

        🚩 曾经这里走的是 `__init__`（会再归一化一次）。而 `save()` 落盘的**已经是**
        归一化过的矩阵（`||row|| ≈ 1`，但 float32 下**不精确等于 1**）
        ⇒ 每次 `load` 都会把 **6.6% 的元素**扰动 ~3e-8（2026-10-09 实测）。
        这个量级远低于任何阈值，所以一直没人发现；但增量重建**逐字节对拍**时它是致命的
        —— 复用行会带着这 3e-8 与全量重建对不上（丙板块的哨兵当场抓到）。
        见 `eval/reindex-prereg-2026-10-09.md` §2.2。
        """
        meta = json.loads((in_dir / "chunks.json").read_text(encoding="utf-8"))
        mat = np.load(in_dir / "vectors.npy")
        chunks = []
        for c in meta["chunks"]:
            d = dict(c)
            if not d.get("embed_text"):
                # 老索引没有这一项。降级 + 出声，别静默糊过去。
                print(f"⚠️ chunk {d.get('chunk_id')} 缺 embed_text，回退用 text"
                      f"（BM25 将看不到标题路径）")
                d["embed_text"] = d["text"]
            chunks.append(Chunk(**d))
        return cls.assemble(chunks, mat, meta["embed_spec"], meta["dim"])


# ============================ BM25 ============================

@dataclass
class _Posting:
    tf: Counter
    dl: int


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.postings: list[_Posting] = []
        self.df: Counter = Counter()
        for c in chunks:
            toks = tokenize(c.embed_text)
            tf = Counter(toks)
            self.postings.append(_Posting(tf, len(toks)))
            for t in tf:
                self.df[t] += 1
        self.N = len(chunks)
        self.avgdl = (sum(p.dl for p in self.postings) / self.N) if self.N else 0.0

    def _idf(self, t: str) -> float:
        df = self.df.get(t, 0)
        return math.log(1 + (self.N - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> np.ndarray:
        """返回【全部】chunk 的 BM25 分（不是 top-k）。

        评测需要完整名次：gold 一定在索引里，所以它永远有名次，
        "未召回"其实是"名次 > k"。只有拿到全量分数才算得出"需要多大的 k"。
        """
        qs = tokenize(query)
        out = np.zeros(self.N, dtype=np.float32)
        if not qs:
            return out
        # 🔴 **必须排序**：`set` 的迭代顺序跨进程随字符串哈希随机化而变，
        #    而这里是逐项累加进 float32 的 `out[i]` ⇒ 累加顺序一变，同一查询的
        #    BM25 分会在 1e-5 量级漂移（实测 17.1378 vs 17.1379），
        #    trace 就**不能逐字节复现**了。排序把顺序钉死（2026-11-27 修）。
        for t in sorted(set(qs)):
            if t not in self.df:
                continue
            idf = self._idf(t)
            for i, p in enumerate(self.postings):
                f = p.tf.get(t, 0)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * p.dl / (self.avgdl or 1))
                out[i] += idf * (f * (self.k1 + 1)) / denom
        return out

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        scores = self.scores(query)
        k = min(k, self.N)
        if k <= 0:
            return []
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [(int(i), float(scores[i])) for i in idx if scores[i] > 0]

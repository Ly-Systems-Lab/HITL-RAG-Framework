"""provider 抽象 —— 本项目的核心仪器，不是接口整洁用的。

两条【独立的】对照轴：
  换 embedder → 取回的 chunk 变、gold rank 变   ⇒ 在测【检索】阶段
  换 generator → 取回的 chunk 不变、只有答案变 ⇒ 在测【生成】阶段
合起来就能把「答错」实测归因到某一半，而不用靠猜。

硬要求：每个 provider 必须自报 dim 与归一化与否。
维度不同的嵌入混进同一个索引会【静默串台】——曲线看着正常，结果是垃圾。
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import requests

from .. import guard


@dataclass
class ProviderInfo:
    spec: str                 # "qwen:text-embedding-v4"
    kind: str                 # "embed" | "gen"
    model: str
    dim: int | None = None    # 仅 embed；未知则填首次调用实测值
    normalized: bool | None = None
    extra: dict | None = None

    def as_trace(self) -> dict:
        d = {"spec": self.spec, "model": self.model}
        if self.dim is not None:
            d["dim"] = self.dim
        if self.normalized is not None:
            d["normalized"] = self.normalized
        return d


class Embedder(ABC):
    info: ProviderInfo

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class Generator(ABC):
    info: ProviderInfo

    @abstractmethod
    def generate(self, prompt: str, system: str | None = None) -> str: ...


def post_json(
    url: str,
    payload: dict,
    headers: dict,
    *,
    timeout: int = 90,
    retries: int = 4,
    tag: str = "http",
) -> dict:
    """带指数退避的 POST。

    重试必须有退避——否则一个持续失败的端点在循环里会变成每秒几十次握手，
    把上游打爆（本项目的姊妹项目真踩过这个坑）。
    只有 429 / 5xx 重试；其余 4xx 立刻抛（重试没有意义）。
    """
    delay = 1.0
    last: Exception | None = None
    for attempt in range(retries):
        # 🆕 v1.1 框架级刹车：**每次尝试前**都查哨兵与预算。
        #    没有活动 Guard（老调用方 / 只读命令）时是零开销的 no-op。
        g = guard.current()
        if g is not None:
            g.before_model(tag)
        timeout_eff = g.http_timeout(timeout) if g is not None else timeout
        try:
            if g is not None:
                g.note_prompt(payload)
            r = requests.post(url, json=payload, headers=headers, timeout=timeout_eff)
            if r.status_code == 200:
                data = r.json()
                if g is not None:
                    g.note_response(data)
                return data
            if r.status_code in (408, 429, 500, 502, 503, 504):
                last = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            else:
                raise RuntimeError(f"{tag} HTTP {r.status_code}: {r.text[:300]}")
        except requests.RequestException as e:
            last = e
        if attempt < retries - 1:
            # 退避也要能被停：不能一觉睡 16 秒，期间喊停没人应
            if g is not None:
                g.interruptible_sleep(delay)
            else:
                time.sleep(delay)
            delay = min(delay * 2, 16.0)
    raise RuntimeError(f"{tag} 重试 {retries} 次仍失败：{last}")

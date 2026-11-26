"""本地 Ollama provider（进程外服务，本身就是一条可观测的边界）。

用 /api/embed 而不是旧的 /api/embeddings：前者一次可传多条，且返回
{"embeddings": [[...], ...]}，顺序稳定。
"""

from __future__ import annotations

from .base import Embedder, Generator, ProviderInfo, post_json


class OllamaEmbedder(Embedder):
    def __init__(self, spec: str, base_url: str, model: str, batch: int = 16):
        self.info = ProviderInfo(spec=spec, kind="embed", model=model, dim=None, normalized=False)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.batch = batch

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            chunk = texts[i:i + self.batch]
            d = post_json(
                f"{self.base_url}/api/embed",
                {"model": self.model, "input": chunk},
                {"Content-Type": "application/json"},
                tag=f"{self.info.spec} embed",
            )
            out.extend(d["embeddings"])
            if self.info.dim is None and out:
                self.info.dim = len(out[0])
        return out


class OllamaGenerator(Generator):
    def __init__(self, spec: str, base_url: str, model: str, temperature: float = 0.0):
        self.info = ProviderInfo(spec=spec, kind="gen", model=model)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature

    def generate(self, prompt: str, system: str | None = None) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        d = post_json(
            f"{self.base_url}/api/chat",
            {"model": self.model, "messages": msgs, "stream": False,
             "options": {"temperature": self.temperature}},
            {"Content-Type": "application/json"},
            tag=f"{self.info.spec} chat",
        )
        return d["message"]["content"]

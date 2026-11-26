"""OpenAI 兼容协议的 provider。

一个实现吃下 通义(DashScope) / DeepSeek / 智谱 / OpenAI ——
它们的 /embeddings 与 /chat/completions 形状一致，只是 base_url 和 key 不同。
这正好兑现「一行切换」：换的是 base_url + model，不是代码。
"""

from __future__ import annotations

from .base import Embedder, Generator, ProviderInfo, post_json

# 已知模型的维度。未知的留 None，首次调用后实测填入。
KNOWN_DIM = {
    "text-embedding-v4": 1024,
    "text-embedding-v3": 1024,
    "embedding-3": 2048,
}

# 各家的单次批量上限不同，取保守值
BATCH_LIMIT = {"dashscope": 10, "deepseek": 10, "zhipu": 64, "openai": 128}


class OpenAICompatEmbedder(Embedder):
    def __init__(self, spec: str, base_url: str, api_key: str, model: str, vendor: str):
        self.info = ProviderInfo(
            spec=spec, kind="embed", model=model,
            dim=KNOWN_DIM.get(model), normalized=False,
        )
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.batch = BATCH_LIMIT.get(vendor, 10)

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            chunk = texts[i:i + self.batch]
            d = post_json(
                f"{self.base_url}/embeddings",
                {"model": self.model, "input": chunk, "encoding_format": "float"},
                {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                tag=f"{self.info.spec} embeddings",
            )
            # OpenAI 协议要求按 index 排序，但别信——按 index 显式还原
            data = sorted(d["data"], key=lambda x: x.get("index", 0))
            out.extend([row["embedding"] for row in data])
            if self.info.dim is None and out:
                self.info.dim = len(out[0])
        return out


class OpenAICompatGenerator(Generator):
    def __init__(self, spec: str, base_url: str, api_key: str, model: str, temperature: float = 0.0):
        self.info = ProviderInfo(spec=spec, kind="gen", model=model)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature

    def generate(self, prompt: str, system: str | None = None) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        d = post_json(
            f"{self.base_url}/chat/completions",
            {"model": self.model, "messages": msgs, "temperature": self.temperature},
            {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            tag=f"{self.info.spec} chat",
        )
        return d["choices"][0]["message"]["content"]

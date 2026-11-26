"""名字 → 实现。这就是「一行切换」的落点。

    --embed qwen:text-embedding-v4      ⇄  --embed ollama:bge-m3
    --gen   qwen:qwen-plus              ⇄  --gen   deepseek:deepseek-chat

spec 语法： "<preset>:<model>"，只在【第一个】冒号处切。
所以 ollama 的 "qwen2.5:7b-instruct" 这种带冒号的模型名也能正确解析。
"""

from __future__ import annotations

from .. import config
from .base import Embedder, Generator
from .demo import HashEmbedder
from .ollama import OllamaEmbedder, OllamaGenerator
from .openai_compat import OpenAICompatEmbedder, OpenAICompatGenerator

PRESETS: dict[str, dict] = {
    "qwen": {
        "vendor": "dashscope",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "key_env": "DASHSCOPE_API_KEY",
        "default_embed": "text-embedding-v4",
        "default_gen": "qwen-plus",
        "note": "通义千问。key 已在 .env 里修好（实测 v4/v3 均 dim=1024）。",
    },
    "deepseek": {
        "vendor": "deepseek",
        "base_url": "https://api.deepseek.com/v1",
        "key_env": "DEEPSEEK_API_KEY",
        "default_embed": None,
        "default_gen": "deepseek-chat",
        "note": "生成可用；官方无嵌入接口。",
    },
    "zhipu": {
        "vendor": "zhipu",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "key_env": "ZHIPU_API_KEY",
        "default_embed": "embedding-3",
        "default_gen": "glm-4-plus",
        "note": "⚠️ 当前 key 余额不足（code 1113），接口形状留着，等充值即用。",
    },
    "ollama": {
        "vendor": "ollama",
        "base_url": config.env("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        "key_env": None,
        "default_embed": "bge-m3",
        "default_gen": "qwen2.5:7b-instruct",
        "note": "本地。嵌入需先 `ollama pull bge-m3`。",
    },
    "demo": {
        "vendor": "local",
        "base_url": None,
        "key_env": None,
        "default_embed": "hash",
        "default_gen": None,
        "note": "离线 demo：确定性 sha1 哈希嵌入。零网络、零 key；只用于跑通链路。",
    },
}


def _split(spec: str) -> tuple[str, str]:
    if ":" not in spec:
        preset = spec
        p = PRESETS.get(preset)
        if not p:
            raise ValueError(f"未知 preset {preset!r}；可选：{list(PRESETS)}")
        return preset, ""
    preset, model = spec.split(":", 1)
    if preset not in PRESETS:
        raise ValueError(f"未知 preset {preset!r}；可选：{list(PRESETS)}")
    return preset, model


def make_embedder(spec: str) -> Embedder:
    preset, model = _split(spec)
    p = PRESETS[preset]
    model = model or p["default_embed"]
    if not model:
        raise ValueError(f"{preset} 没有默认嵌入模型，请显式写成 {preset}:<model>")
    full = f"{preset}:{model}"

    if preset == "demo":
        return HashEmbedder(full)
    if preset == "ollama":
        return OllamaEmbedder(full, p["base_url"], model)

    key = config.require_env(p["key_env"])
    return OpenAICompatEmbedder(full, p["base_url"], key, model, p["vendor"])


def make_generator(spec: str) -> Generator:
    preset, model = _split(spec)
    p = PRESETS[preset]
    model = model or p["default_gen"]
    full = f"{preset}:{model}"

    if preset == "demo":
        raise ValueError("demo 没有生成器：它只演示检索与 trace，不调模型。"
                         "需要生成时用 qwen / deepseek / ollama。")
    if preset == "ollama":
        return OllamaGenerator(full, p["base_url"], model)

    key = config.require_env(p["key_env"])
    return OpenAICompatGenerator(full, p["base_url"], key, model)

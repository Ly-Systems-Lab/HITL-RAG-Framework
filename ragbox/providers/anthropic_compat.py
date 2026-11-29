"""Anthropic Messages 协议的 provider（阿里云 MaaS 的 `/apps/anthropic` 端点）。

**为什么不塞进 `openai_compat.py`**：这两家不是「形状差异」，是**协议差异**——

| | OpenAI 兼容 | Anthropic Messages |
|---|---|---|
| 路径 | `POST /chat/completions` | `POST /v1/messages` |
| system | 一条 `role=system` 消息 | **顶层 `system` 字段** |
| `max_tokens` | 可选 | 🔴 **必填**（不填 400） |
| 响应 | `choices[0].message.content` | **`content` 块数组**，要拼 text 块 |

塞进同一个实现会让「换协议」变成隐式分支，出错时归因不了——违背本项目
「provider 层是仪器」的初衷。所以独立一个文件，registry 按 `gen_protocol` 选。

实测（2026-11-29，MaaS `qwen-plus`）：`/v1/messages` 200；同一 key 打
`/chat/completions` 与 `/embeddings` 都是 404 `Not support` ⇒ **嵌入不走这里**。
"""

from __future__ import annotations

import sys

from .base import Generator, ProviderInfo, post_json

# Anthropic 协议要求 max_tokens 必填。4096 够本项目所有提示词（选择步输出块号、
# 判读输出 RANK/WHY 的 JSON）；真被截断时会打一条 stderr 警告，不静默。
DEFAULT_MAX_TOKENS = 4096


class AnthropicCompatGenerator(Generator):
    def __init__(
        self,
        spec: str,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ):
        self.info = ProviderInfo(spec=spec, kind="gen", model=model)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = int(max_tokens or DEFAULT_MAX_TOKENS)

    def generate(self, prompt: str, system: str | None = None) -> str:
        body: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        # system 是顶层字段，不是一条消息 —— 写成 role=system 会被端点当普通用户消息。
        if system:
            body["system"] = system

        d = post_json(
            f"{self.base_url}/v1/messages",
            body,
            {
                # 两个头都带：官方 Anthropic 用 x-api-key，部分网关只认 Bearer。
                # 实测阿里云 MaaS 两个都接受，同时带不会冲突。
                "Authorization": f"Bearer {self.api_key}",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            tag=f"{self.info.spec} messages",
        )

        if d.get("stop_reason") == "max_tokens":
            print(
                f"[{self.info.spec}] ⚠️ 输出被 max_tokens={self.max_tokens} 截断；"
                f"解析失败时先怀疑这里（QWEN_GEN_MAX_TOKENS 可调）",
                file=sys.stderr,
            )

        blocks = d.get("content") or []
        # 只拼 text 块；thinking / tool_use 等块若出现一律跳过（本项目的提示词不产生它们）。
        return "".join(
            b.get("text", "")
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        )

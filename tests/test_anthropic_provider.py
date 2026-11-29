"""Anthropic Messages 适配器（🆕 2026-11-29）的回归测试。

**为什么单独测协议**：换端点时最容易犯的不是「key 错」，是「协议没跟着换」——
请求仍然打 `/chat/completions`，端点回 404 `Not support`，而报错信息里
**没有**任何「你用错了协议」的线索。这里钉住三件事：

1. **请求形状**：`/v1/messages`、`system` 在**顶层**、`max_tokens` **必填**、
   带 `anthropic-version` 头；
2. **响应解析**：`content` 是块数组，只拼 `text` 块（thinking 等块跳过）；
3. **registry 路由**：`gen_protocol=anthropic` 走新适配器，**嵌入不受影响**
   ——仍然走 OpenAI 兼容的公共 `base_url`。

跑法：python tests/test_anthropic_provider.py
（零网络：`post_json` 被替换成内存假函数。）
"""
import contextlib
import io
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragbox import config  # noqa: E402
from ragbox.providers import anthropic_compat, registry  # noqa: E402
from ragbox.providers.anthropic_compat import (  # noqa: E402
    DEFAULT_MAX_TOKENS,
    AnthropicCompatGenerator,
)
from ragbox.providers.openai_compat import (  # noqa: E402
    OpenAICompatEmbedder,
    OpenAICompatGenerator,
)

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("  ✅ " if cond else "  ❌ ") + name + ("" if cond else f" | {detail}"))
    if not cond:
        FAILS.append(name)


# ---------------------------------------------------------------- 假 HTTP
CAPTURED: dict = {}


def fake_post(url, payload, headers, **kw):
    CAPTURED.update(url=url, payload=payload, headers=headers, kw=kw)
    return {
        "content": [
            {"type": "text", "text": "RANK: 1,2"},
            {"type": "thinking", "thinking": "内部推理，不该进答案"},
            {"type": "text", "text": "\nWHY: ok"},
        ],
        "stop_reason": "end_turn",
    }


print("== 1. 请求形状 ==")
_orig = anthropic_compat.post_json
anthropic_compat.post_json = fake_post
try:
    g = AnthropicCompatGenerator(
        "qwen:qwen-plus", "https://example.test/apps/anthropic/", "k", "qwen-plus"
    )
    out = g.generate("从这些块里挑", system="你是筛选器")
finally:
    anthropic_compat.post_json = _orig

p = CAPTURED["payload"]
check("URL 是 <base>/v1/messages（base 末尾斜杠已去）",
      CAPTURED["url"] == "https://example.test/apps/anthropic/v1/messages", CAPTURED["url"])
check("model 原样传给端点", p.get("model") == "qwen-plus")
check("max_tokens 必填且有默认值", p.get("max_tokens") == DEFAULT_MAX_TOKENS, str(p.get("max_tokens")))
check("temperature 默认 0", p.get("temperature") == 0.0, str(p.get("temperature")))
check("system 是顶层字段", p.get("system") == "你是筛选器")
check("messages 只有一条 user", p.get("messages") == [{"role": "user", "content": "从这些块里挑"}])
h = CAPTURED["headers"]
check("带 anthropic-version 头", h.get("anthropic-version") == "2023-06-01")
check("带 x-api-key 与 Bearer（两种网关都认）",
      h.get("x-api-key") == "k" and h.get("Authorization") == "Bearer k")
check("只拼 text 块（thinking 被跳过）", out == "RANK: 1,2\nWHY: ok", repr(out))

print()
print("== 2. 无 system / 自定义 max_tokens ==")
anthropic_compat.post_json = fake_post
try:
    g2 = AnthropicCompatGenerator(
        "qwen:qwen-plus", "https://example.test/apps/anthropic", "k", "qwen-plus",
        max_tokens=777,
    )
    g2.generate("无 system")
finally:
    anthropic_compat.post_json = _orig
p2 = CAPTURED["payload"]
check("system=None 时不下发 system 键", "system" not in p2)
check("max_tokens 可配置", p2.get("max_tokens") == 777)

print()
print("== 3. 截断必须出声（不静默） ==")


def fake_truncated(url, payload, headers, **kw):
    return {"content": [{"type": "text", "text": "RANK: 1"}], "stop_reason": "max_tokens"}


anthropic_compat.post_json = fake_truncated
try:
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        AnthropicCompatGenerator("qwen:qwen-plus", "https://x", "k", "qwen-plus").generate("x")
finally:
    anthropic_compat.post_json = _orig
check("stop_reason=max_tokens 打 stderr 警告", "截断" in buf.getvalue(), repr(buf.getvalue()[:80]))

print()
print("== 4. registry 路由（嵌入与生成分道） ==")
_saved_key = config._ENV.get("DASHSCOPE_API_KEY")
config._ENV["DASHSCOPE_API_KEY"] = "test-key"
_q = registry.PRESETS["qwen"]
_saved = (_q["gen_base_url"], _q["gen_protocol"])
try:
    _q["gen_base_url"] = "https://example.test/apps/anthropic"
    _q["gen_protocol"] = "anthropic"
    gen = registry.make_generator("qwen:qwen-plus")
    check("anthropic 协议 → AnthropicCompatGenerator", isinstance(gen, AnthropicCompatGenerator), type(gen).__name__)
    check("生成走 gen_base_url", gen.base_url == "https://example.test/apps/anthropic", gen.base_url)

    emb = registry.make_embedder("qwen:text-embedding-v4")
    check("嵌入仍是 OpenAICompatEmbedder", isinstance(emb, OpenAICompatEmbedder), type(emb).__name__)
    check("嵌入仍走公共 DashScope（不被生成端点带偏）",
          "dashscope.aliyuncs.com/compatible-mode" in emb.base_url, emb.base_url)

    _q["gen_base_url"] = ""
    _q["gen_protocol"] = "openai"
    gen2 = registry.make_generator("qwen:qwen-plus")
    check("openai（默认）→ OpenAICompatGenerator", isinstance(gen2, OpenAICompatGenerator), type(gen2).__name__)

    # 成对改错：URL 是 Anthropic，协议没改
    _q["gen_base_url"] = "https://example.test/apps/anthropic"
    _q["gen_protocol"] = "openai"
    try:
        registry.make_generator("qwen:qwen-plus")
        msg = ""
    except ValueError as e:
        msg = str(e)
    check("URL=anthropic 但协议=openai → 直接报错并点名 QWEN_GEN_PROTOCOL",
          "QWEN_GEN_PROTOCOL=anthropic" in msg, msg[:100])

    _q["gen_protocol"] = "foo"
    try:
        registry.make_generator("qwen:qwen-plus")
        msg = ""
    except ValueError as e:
        msg = str(e)
    check("未知协议 → 报错", "gen_protocol" in msg, msg[:100])

    # QWEN_GEN_MAX_TOKENS 坏值不许静默回落
    _q["gen_base_url"] = "https://example.test/apps/anthropic"
    _q["gen_protocol"] = "anthropic"
    config._ENV["QWEN_GEN_MAX_TOKENS"] = "abc"
    try:
        registry.make_generator("qwen:qwen-plus")
        msg = ""
    except ValueError as e:
        msg = str(e)
    finally:
        config._ENV.pop("QWEN_GEN_MAX_TOKENS", None)
    check("QWEN_GEN_MAX_TOKENS 坏值 → 报错", "QWEN_GEN_MAX_TOKENS" in msg, msg[:100])
finally:
    _q["gen_base_url"], _q["gen_protocol"] = _saved
    if _saved_key is None:
        config._ENV.pop("DASHSCOPE_API_KEY", None)
    else:
        config._ENV["DASHSCOPE_API_KEY"] = _saved_key

print()
if FAILS:
    print(f"❌ {len(FAILS)} 项失败：{FAILS}")
    sys.exit(1)
print("✅ 全过")

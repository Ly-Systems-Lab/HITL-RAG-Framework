"""按 `.env` 决定检索层级：嵌入 → 挑选（`--gen`）→ 重排（`--judge-gen`）。

设计（2026-12-21 用户定）：
  · `.env` 填了哪些层的模型信息，默认就跑到哪一层——这就是用户的本意。
  · 缺某一层的模型（对应 provider 的 API key 为空 / 占位符）⇒ 自动降级：
      缺重排层 → 只做检索 + 挑选；
      缺挑选层（或同时缺挑选+重排）→ 只做普通检索（嵌入 + BM25 + RRF）。
  · 三层模型都可由 `.env` 覆盖，不锁死具体模型名：
      RAGBOX_MODEL_EMBED / RAGBOX_MODEL_SELECT / RAGBOX_MODEL_JUDGE
    未填时用默认参考值；写 `none` / `off` 可显式关闭该可选层。
  · 全是**静态检查**：只读配置，不发网络请求、不调模型。
  · 嵌入层是普通检索的前提，不在可选降级内：缺 key 时由 make_embedder 明确报错。

`demo:*` 是离线演示嵌入（零 key）：自动模式下不启用挑选/重排，保证 demo 永远离线。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import config

EMBED_DEFAULT = "qwen:text-embedding-v4"
SELECT_DEFAULT = "qwen:qwen-plus"
JUDGE_DEFAULT = config.JUDGE_GEN_DEFAULT          # 唯一来源仍是 config.py

ENV_EMBED = "RAGBOX_MODEL_EMBED"
ENV_SELECT = "RAGBOX_MODEL_SELECT"
ENV_JUDGE = "RAGBOX_MODEL_JUDGE"

_OFF_VALUES = {"none", "off", "0", "false", "no"}


@dataclass
class Tier:
    embed: str
    select: str | None = None
    judge: str | None = None
    skipped: list[dict] = field(default_factory=list)

    @property
    def name(self) -> str:
        if self.select and self.judge:
            return "full"
        if self.select:
            return "select"
        return "retrieval"

    def as_dict(self) -> dict:
        return {
            "tier": self.name,
            "models": {
                "embed": self.embed,
                "select": self.select,
                "judge": self.judge,
            },
            "skipped": list(self.skipped),
        }


def _looks_placeholder(value: str) -> bool:
    """`.env.example` 里的占位符（`sk-xxxx…` / `xxxx.xxxx`）不算填了 key。"""
    return "xxxx" in value.strip().lower()


def _key_present(env_key: str, get) -> bool:
    v = (get(env_key) or "").strip()
    return bool(v) and not _looks_placeholder(v)


def _check_spec(spec: str, *, kind: str, get) -> tuple[bool, str]:
    """静态检查一个 `preset:model` 能不能用。`kind` = embed / select / judge。"""
    from .providers.registry import PRESETS   # 延迟导入：registry 会拉 provider 实现

    spec = (spec or "").strip()
    if not spec:
        return False, "模型名为空"
    if ":" in spec:
        preset, model = spec.split(":", 1)
    else:
        preset, model = spec, ""
    p = PRESETS.get(preset)
    if p is None:
        return False, f"未知 provider preset {preset!r}"
    if preset == "demo":
        if kind == "embed":
            return True, ""
        return False, "demo 不提供生成模型（离线演示）"
    if kind == "embed" and not (model or p.get("default_embed")):
        return False, f"{preset} 没有默认嵌入模型"
    if kind in ("select", "judge") and not (model or p.get("default_gen")):
        return False, f"{preset} 没有默认生成模型"
    key_env = p.get("key_env")
    if key_env and not _key_present(key_env, get):
        return False, f"缺少 {key_env}"
    return True, ""


def resolve_tier(
    *,
    embed: str | None = None,
    select: str | None = None,
    no_select: bool = False,
    judge: bool | None = None,
    judge_gen: str | None = None,
    env_map: dict | None = None,
) -> Tier:
    """解析本次检索层级。**零模型调用**。

    参数：
      embed      显式 `--embed`；None ⇒ 读 RAGBOX_MODEL_EMBED / 默认参考值
      select     显式 `--gen`；None ⇒ 读 RAGBOX_MODEL_SELECT / 默认参考值（缺 key 降级）
      no_select  `--no-gen`：强制普通检索
      judge      `--judge` / `--no-judge` / None=自动
      judge_gen  显式 `--judge-gen`
      env_map    仅测试用：替代 config.env 的映射（不传则读真实 .env + 进程环境）
    """
    def get(key: str, default: str | None = None) -> str | None:
        if env_map is not None:
            return env_map.get(key, default)
        return config.env(key, default)

    embed_spec = ((embed or "").strip()
                  or (get(ENV_EMBED) or "").strip()
                  or EMBED_DEFAULT)
    is_demo = embed_spec.lower().startswith("demo:")
    skipped: list[dict] = []

    # ---- 挑选层 ---------------------------------------------------------
    select_disabled = False
    if no_select:
        sel = None
        select_disabled = True
    elif select is not None and str(select).strip():
        sel = str(select).strip()          # 显式指定：不做静默降级，交给 make_generator 报错
    else:
        raw = (get(ENV_SELECT) or "").strip()
        if raw.lower() in _OFF_VALUES:
            sel = None
            select_disabled = True
        elif is_demo:
            sel = None
            skipped.append({"layer": "select",
                            "reason": "demo 嵌入是离线演示，不启用生成层"})
        else:
            cand = raw or SELECT_DEFAULT
            ok, why = _check_spec(cand, kind="select", get=get)
            if ok:
                sel = cand
            else:
                sel = None
                skipped.append({"layer": "select", "reason": why})

    # ---- 重排层 ---------------------------------------------------------
    if judge is False:
        j_sel = None
    elif sel is None:
        j_sel = None
        if not select_disabled and judge is not False:
            # 没有挑选层就没有「已挑中的块」可排 ⇒ 重排一并关闭
            skipped.append({"layer": "judge", "reason": "无可用挑选层"})
    else:
        if judge_gen is not None and str(judge_gen).strip():
            raw = str(judge_gen).strip()
            cand = raw
        else:
            raw = (get(ENV_JUDGE) or "").strip()
            cand = raw or JUDGE_DEFAULT
        if raw.lower() in _OFF_VALUES:
            j_sel = None
        else:
            ok, why = _check_spec(cand, kind="judge", get=get)
            if ok:
                j_sel = cand
            else:
                j_sel = None
                skipped.append({"layer": "judge", "reason": why})

    return Tier(embed=embed_spec, select=sel, judge=j_sel, skipped=skipped)

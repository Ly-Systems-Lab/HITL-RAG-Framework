"""next_actions —— 把一条 trace 翻译成「下一步能按的按钮」。

🔴 三条铁律：

1. **纯函数、零模型、零写盘**：只读 `report.build_report()` 的返回值。
   UI 的核心产物是 trace + next_actions，不是聊天记录。
2. **只给机械可派生的动作**：每条规则都必须能指向 trace 里**已有**的字段。
   派生不出来的（"要不要换语料"这种判断题）不在这里，留给人在备注里写。
3. **schema 固定**：`{id, label, kind, params, why, default_eligible}`，
   `kind ∈ {ask, judge, view_trace, clear_stop}`。
   服务端**只认 `id`**，`params` 由服务端自己重算 —— 绝不接受客户端传命令。
4. **移除护栏的动作不是默认**：`default_eligible=false` 的动作稳定排在最后，
   一条默认都没有时 `default_id=None`（见 `default_action_id`）。
"""

from __future__ import annotations

import re
import sys

from .config import JUDGE_GEN_DEFAULT

KINDS = ("ask", "judge", "view_trace", "clear_stop")

# 🚩 移除护栏的动作**永不作默认**：默认必须是「不加风险」的那条。
#    2026-11-30 实证：第三轮的新 trace 只剩 `disable_scope_strip`，
#    它成为默认 ⇒ 操作员照默认执行时，--why / --simulate 都不触发（洞）。
#    关掉范围词剥离会**换掉整个候选池**，是否值得必须由人/操作员给出理由。
NEVER_DEFAULT = {"disable_scope_strip"}

# 预算再加也有天花板：超过这个数，问题多半不在预算（是切块或语料没写）
MAX_BUDGET = 24000
MIN_BUDGET = 16000

# 🚩 「这条 trace 里没有这个字段」 ≠ 「这个字段的值是 None」。
#    前者要回落到 UI 启动参数，后者是**真值**（例：那次运行本来就没开 gen / 没设阈值）。
#    2026-11-29 修：此前用 `merged.get(k, cfg.get(k))`，而 `merged` 里键永远存在
#    ⇒ 回落永不生效 ⇒ UI 的 `--gen` / `--corpus` / `--min-sim` 在**新查询**上被静默丢掉。
_MISSING = object()

# 只允许 spec / corpus 里出现这些字符 —— 它们最终会进 argv，不能带空格或引号。
SAFE_SPEC = re.compile(r"^[A-Za-z0-9_.:-]{1,120}$")
SAFE_CORPUS = re.compile(r"^[A-Za-z0-9_,-]{1,120}$")


def check_spec(v: str) -> str:
    if not SAFE_SPEC.match(v or ""):
        raise ValueError(f"非法的 provider 规格：{v!r}")
    return v


def check_corpus(v: str) -> str:
    if not SAFE_CORPUS.match(v or ""):
        raise ValueError(f"非法 corpus：{v!r}")
    return v


def _action(id: str, label: str, kind: str, params: dict, why: str) -> dict:
    assert kind in KINDS, f"未知动作类型 {kind!r}"
    return {"id": id, "label": label, "kind": kind, "params": params, "why": why,
            "default_eligible": id not in NEVER_DEFAULT}


def default_action_id(actions: list[dict]) -> str | None:
    """默认动作：第一条 `default_eligible=true` 的 id；一条都没有 ⇒ `None`。

    **不按「列表第 0 条」算**——`next_actions` 已把无资格的动作稳定排到最后，
    但这里仍按字段找，避免调用方复述排序假设。
    """
    for a in actions or []:
        if a.get("default_eligible"):
            return a.get("id")
    return None


def next_actions(report: dict) -> list[dict]:
    """report dict → 动作列表。**永远返回列表，不抛异常**。"""
    if not isinstance(report, dict):
        return []
    fun = report.get("funnel") or {}
    cfg = report.get("config") or {}
    judge = report.get("judge") or {}
    out: list[dict] = []

    # ① 被停 → 唯一有意义的动作是「按原问题重跑」
    if (report.get("status") or "completed") == "stopped":
        out.append(_action(
            "rerun_stopped", "按原问题重跑", "ask", {},
            "上次运行被停止，结果不是一次完整查询",
        ))

    # ② 有块被预算挤掉
    n_dropped = fun.get("n_dropped")
    if isinstance(n_dropped, int) and n_dropped > 0:
        base = cfg.get("budget_chars") or 8000
        target = min(MAX_BUDGET, max(MIN_BUDGET, int(base) * 2))
        if target > base:
            out.append(_action(
                "increase_budget", f"把预算 {base}→{target} 字重跑", "ask",
                {"budget_chars": target}, f"有 {n_dropped} 块被预算挤掉",
            ))

    # ③ 只检索、没做选择（没有筛选模型）
    if fun.get("sel_state") == "skipped" and \
            "未提供筛选模型" in (fun.get("sel_reason") or ""):
        # ⚠️ 措辞：它**不改检索**（取回还是那一批），只是多一步「从候选池里挑块」。
        #    叫「重构检索」会让读者以为取回本身变了 —— 这与「大模型只是过滤器」的边界冲突。
        out.append(_action(
            "add_selector", "深度排查：让 AI 挑出能回答的块重跑", "ask",
            {"gen": "qwen:qwen-plus"},
            "本次只检索、没让 AI 挑块（重跑会多一次模型调用）",
        ))

    # ④ 选择步跑了，但一块也没挑中
    picked = fun.get("picked") or []
    if fun.get("sel_state") == "done" and not picked:
        k = cfg.get("k") or 8
        n = fun.get("n_chunks") or k
        new_k = min(int(n), int(k) * 2)
        if new_k > k:
            out.append(_action(
                "increase_k", f"把 k {k}→{new_k} 重跑", "ask",
                {"k": new_k}, "选择步跑了，但一块也没挑中",
            ))

    # ⑤ 范围词被剥离
    if fun.get("scope_triggered"):
        word = fun.get("strip_word") or ""
        out.append(_action(
            "disable_scope_strip", "关掉范围词剥离重跑", "ask",
            {"strip_scope": False}, f"本次剥掉了「{word}」，检索用的是改写后的查询",
        ))

    # ⑥ 有挑中的块，但没跑判读
    if picked and not judge.get("present"):
        out.append(_action(
            "run_judge", "对已挑中的块跑判读", "judge", {},
            "有挑中的块，但这条 trace 没有判读事件",
        ))

    # ⑦ 默认位：无资格的动作稳定排到最后（有默认时第 0 条仍是默认；没有则第 0 条也不合格）
    out.sort(key=lambda a: not a["default_eligible"])
    return out


def to_argv(
    action: dict,
    *,
    run: dict | None = None,
    cfg: dict | None = None,
    query: str = "",
    trace_id: str = "",
    new_trace_id: str | None = None,
) -> list[str]:
    """动作 → 可直接 `subprocess.run` 的 argv。**唯一映射点**。

    UI 的按钮与 v1.2 操作员共用这一份，避免「两处各拼一套、改一处忘另一处」。
    纯函数：不读盘、不调模型；只吃显式传入的 `run` / `cfg`。

    参数来源（优先级从高到低）：
      ① `action["params"]`（`next_actions` 机械派生）
      ② `run`（那条 trace 的 `run` 事件 —— 「按原样重跑」的真值）
      ③ `cfg`（本次 UI 启动参数）
    """
    if not isinstance(action, dict):
        raise ValueError("action 必须是 dict")
    kind = action.get("kind")
    p = dict(action.get("params") or {})
    run = run or {}
    cfg = cfg or {}

    if kind == "ask":
        merged = {
            "embed": run.get("embed_spec"),
            # ⚠️ 三处都用 `_MISSING` 区分「字段不存在」与「字段存在但为 None」：
            #    新查询（run={}）要取 UI 启动配置；重跑已有 trace（run 有值）要保真。
            "gen": run.get("gen_spec", _MISSING),
            "corpus": (",".join(run.get("corpus") or []) or None)
                      if "corpus" in run else _MISSING,
            "k": run.get("k"),
            "budget_chars": run.get("budget_chars"),
            "min_sim": run.get("min_sim", _MISSING),
            "strip_scope": run.get("strip_scope", True),
        }
        merged.update(p)

        embed = check_spec(str(merged.get("embed") or cfg.get("embed")))
        argv = [sys.executable, "-u", "-m", "ragbox", "ask", query,
                "--embed", embed, "--json"]
        if new_trace_id or trace_id:
            argv += ["--trace-id", new_trace_id or trace_id]
        gen = merged.get("gen")
        if gen is _MISSING:
            gen = cfg.get("gen")
        if gen:
            argv += ["--gen", check_spec(str(gen))]
        else:
            # 配置里没有挑选层（降级/重跑纯检索 trace）⇒ 显式关掉，
            # 否则 worker 的 .env 自动选层会把 `gen=None` 重新解释成「自动开」。
            argv += ["--no-gen"]
        corpus = merged.get("corpus")
        if corpus is _MISSING:
            corpus = cfg.get("corpus")
        if corpus:
            argv += ["--corpus", check_corpus(str(corpus))]
        argv += ["-k", str(int(merged.get("k") or cfg.get("k")))]
        argv += ["--budget", str(int(merged.get("budget_chars") or cfg.get("budget")))]
        min_sim = merged.get("min_sim")
        if min_sim is _MISSING:
            min_sim = cfg.get("min_sim")
        if min_sim is None:          # 那次运行本就没设阈值 ⇒ CLI 用 -1.0 表示「关」
            min_sim = -1.0
        argv += ["--min-sim", str(float(min_sim))]
        if not merged.get("strip_scope", True):
            argv += ["--no-strip-scope"]
        if not cfg.get("judge", True):
            argv += ["--no-judge"]
        elif cfg.get("judge_gen"):
            argv += ["--judge-gen", check_spec(str(cfg["judge_gen"]))]
        if cfg.get("max_steps") is not None:
            argv += ["--max-steps", str(int(cfg["max_steps"]))]
        if cfg.get("max_tokens") is not None:
            argv += ["--max-tokens", str(int(cfg["max_tokens"]))]
        if cfg.get("max_seconds") is not None:
            argv += ["--max-seconds", str(float(cfg["max_seconds"]))]
        return argv

    if kind == "judge":
        # 判读模型与选择模型**分开**：同一个模型自评不算互证。
        # 默认值住在 `config.py`（唯一一处定义）——本模块保持纯函数、不拽进模型层。
        model = check_spec(str(cfg.get("judge_gen") or JUDGE_GEN_DEFAULT))
        return [sys.executable, "-u", "-m", "ragbox", "judge", trace_id,
                "--gen", model, "--write", "--json"]

    if kind == "view_trace":
        return [sys.executable, "-u", "-m", "ragbox", "report", trace_id, "--json"]

    if kind == "clear_stop":
        return [sys.executable, "-u", "-m", "ragbox", "stop", "--clear", "--json"]

    raise ValueError(f"未知动作类型 {kind!r}；只认 {KINDS}")
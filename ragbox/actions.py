"""next_actions —— 把一条 trace 翻译成「下一步能按的按钮」。

🔴 三条铁律：

1. **纯函数、零模型、零写盘**：只读 `report.build_report()` 的返回值。
   UI 的核心产物是 trace + next_actions，不是聊天记录。
2. **只给机械可派生的动作**：每条规则都必须能指向 trace 里**已有**的字段。
   派生不出来的（"要不要换语料"这种判断题）不在这里，留给人在备注里写。
3. **schema 固定**：`{id, label, kind, params, why}`，
   `kind ∈ {ask, judge, view_trace, clear_stop}`。
   服务端**只认 `id`**，`params` 由服务端自己重算 —— 绝不接受客户端传命令。
"""

from __future__ import annotations

KINDS = ("ask", "judge", "view_trace", "clear_stop")

# 预算再加也有天花板：超过这个数，问题多半不在预算（是切块或语料没写）
MAX_BUDGET = 24000
MIN_BUDGET = 16000


def _action(id: str, label: str, kind: str, params: dict, why: str) -> dict:
    assert kind in KINDS, f"未知动作类型 {kind!r}"
    return {"id": id, "label": label, "kind": kind, "params": params, "why": why}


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

    return out
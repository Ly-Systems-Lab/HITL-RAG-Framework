# 操作员协议（v1.2 · 参考契约）

给外部 agent（Codex / OpenCode / Claude Code 等）的最小契约：

> **你只决定「下一步按哪个按钮」，不决定「问什么」和「什么算到了」。**

本文件是**参考实现**，不是规范。它描述框架自带的动作集与执行器；
提问、备注、答案标准始终由人掌握。

---

## 一、循环

```text
① python -m ragbox traces --json                  # 找 trace（或由人直接给 tid）
② python -m ragbox report <tid> --json            # 读 next_actions
③ python -m ragbox act <tid> <action_id> --json   # 真跑
④ 用返回的 child.trace_id 回到 ②
```

- `next_actions` 的**列表顺序就是优先级**。
- **默认以 `report --json` 顶层的 `default_id` 为准**；`next_actions[i].default_eligible`
  是同一规则的字段化。两者不一致（不应发生）⇒ **停下报告，不要自行选一个**。
- `disable_scope_strip` 是**移除护栏**的动作（它会换掉整个候选池），**永不作默认**：
  只剩它时 `default_id=null`，执行它也算**偏离**，必须 `--why`。
- 想偏离默认：**先模拟，再 `act --why`**。
  1. `python -m ragbox diagnose <tid> --simulate <你要选的那个 action> --json`
  2. 把「谁进谁出」写进 `--why`（照抄输出）：
     - `simulable=true` ⇒ **至少一个前→后数字**（如 `codex 4→0`、`池 13→15`）；
     - `simulable=false` ⇒ 照抄 `simulation.reason` 的原文
       （如「要生成模型或完整重跑，检索层模拟不了」）。
  3. 再 `act`。
     - `--simulate` 的代价：1 次嵌入、0 生成、0 写盘。
     - `act` 本身的代价看动作的 `why`；`kind=ask` 会生成并写一条新 trace。
  - 只写「会变差」「会丢上下文」而**没有数字** ⇒ 视为未审计
    （`--why` 是自由文本，程序拦不住它的内容，这条靠自证）。
  - 「算不算审计」由**人/审计者**判定；程序只保证你有没有写 `--why`。
  - `--why` 本身仍是硬门槛：**不写会被拒绝（rc=2）**。
- 拿不准就先 `act --dry-run --json` 看 `argv`；它**不 spawn、不写台账**。

## 二、退出码

| rc | 含义 | 你该做什么 |
|---|---|---|
| 0 | 子进程成功 | 读 `child.trace_id`，回到 ② |
| 1 | 无 trace / 无此动作 / **子进程失败** | **不要自己重试**；交给人。人修好环境后可对**同一源 trace** 重新 `act`（源 trace 不变）。⚠️ `target_trace_id` 只是**预分配的名字**，失败时可能并不存在 |
| 2 | 参数错误 / 偏离默认没写 `--why` | 修正调用，不要重试原样 |
| 3 | 被急停（STOP 哨兵） | **不要绕开**；等人清哨兵 |

> `act --json` 里：`ok` = act 自己是否**接受并执行**了这条命令（被拒绝时 false）；
> `exit_code` = 本次 act 的退出码（子进程失败时就是子进程的 rc，`child_rc` 与它相同）。
> **分支一律以 `exit_code` 为准**；`ok=true` 不代表子进程成功。

## 三、允许与禁止

**允许**：

- `report` / `traces` / `show` / `diagnose`（只读、零模型、零写盘）；
- `diagnose --simulate <action_id>`（只嵌入 1 次、零生成、零写盘）；
- `act`（白名单执行）；`act --dry-run`。

> 只有在**打算偏离默认**、或你要判断「池里是不是缺词」时，才需要跑 `diagnose`；
> 默认路径**不需要**额外诊断。它只报「这个词语料里有几块、你当前池里有几块」，不给建议。

**禁止**：

- 直接 `ask` 换一个问题、改问题文本，或代替人定 gold；
- 绕过 `act` 自拼 `python -m ragbox ...` 命令；
- 修改 `next_actions`、修改语料、自动补语料；
- 急停后继续执行、清别人的哨兵。

## 四、审计

每次真跑落 `data/operator/decisions.jsonl`（append-only）：

```json
{"decision_id":"d-…","phase":"start","trace_id":"…","action_id":"…",
 "default_id":"…","overridden":false,"why":"","argv":[…],"target_trace_id":"…"}
{"decision_id":"d-…","phase":"end","exit_code":0}
```

- 只有 `start` 没有 `end` ⇒ 那次 `act` 自己中途死了。
- 源 trace **一个字节不动**；执行结果在新 trace（ask）或旁路文件（judge）。

## 五、示例

```powershell
# 默认路（第 0 条就是默认，不需要 --why）
python -m ragbox act t-YYYYMMDD-HHMMSS-XXXX add_selector --json

# 偏离路：先模拟，再把「谁进谁出」写进 --why
python -m ragbox diagnose t-YYYYMMDD-HHMMSS-XXXX --simulate disable_scope_strip --json
python -m ragbox act t-YYYYMMDD-HHMMSS-XXXX disable_scope_strip `
  --why "模拟显示池 13→15，但答案块会被换掉；我要的是换池" --json
```

## 六、契约的边界（请一起读）

1. **这是自证契约**：程序不校验 `--why` 的内容，只校验「有没有写」。
   写了数字或 `reason` 才算审计；写一句空话不算。
2. **`--simulate` 只覆盖检索层**：选择/生成层的后果不在这个工具里。
3. **动作集由框架派生**：你是在选按钮，不是改检索器、改语料、改问题。
4. **你不决定问题、备注、gold**：这三样永远归人。
5. **拿不准就停**：停下来交给人，比自作主张更符合这份契约。

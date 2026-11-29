# 操作员协议（v1.2 · 参考契约）

给外部 agent（Codex / OpenCode / Claude Code 等）的最小契约：

> **你只决定「下一步按哪个按钮」，不决定「问什么」和「什么算到了」。**

本文件是 **RAGBox v1.2 参考实现的操作员契约**：它描述这套实现**实际会怎么回应你**
（动作集、默认、rc、台账），以及你可以按哪些按钮。换一套实现，以那套实现的输出为准。
在 RAGBox 仓库内，它是操作员**唯一需要读**的契约文件。
提问、备注、答案标准始终由人掌握。

---

## 一、循环

```text
① python -m ragbox traces --json                  # 找 trace（或由人直接给 tid）
② python -m ragbox report <tid> --json            # 读 next_actions
③ python -m ragbox act <tid> <action_id> --json   # 真跑
④ 用返回的 child.trace_id 回到 ②
⑤ next_actions 为空 ⇒ 没有按钮可按：**回路结束**，把 trace 交给人
```

- `next_actions` 的**列表顺序就是优先级**。
- **默认以 `report --json` 顶层的 `default_id` 为准**。
  本实现保证：只要有 `default_eligible=true` 的动作，`default_id` 就是
  `next_actions[0].id`，且它排在最前；没有可默认动作时 `default_id=null`。
  这两条在本实现里是**同一件事**（列表已按 eligible 优先排序）。
  若你看到 `default_id != next_actions[0].id`，按下一行的「停下报告」处理，
  不要自行判断是排序异常还是默认异常。
- 一致性判据：`default_id` 必须等于**第一条** `default_eligible=true` 的 id；
  若没有任何 `default_eligible=true`，`default_id` 必须为 `null`。
  你看到别的组合 ⇒ **停下报告，不要自行选一个**。
- 多条 `default_eligible=true` 时，只有 `default_id` 那一条免 `--why`；
  选其余任何一条仍算**偏离**。
- `next_actions` 为空**不是错误**：不要另起 `ask`、不要改问题、不要重试。
- `report --json` 里的 `clues` 是**给人读的旁注**（预算/范围提示），
  **不是动作依据**；选动作只看 `next_actions` 与 `default_id`。它可能为空。
  你可以把 clue **原样转述**给人；若它暗示的动作**不在** `next_actions` 里，
  停手交人（把 clue 一并给人），不要据此自行选动作。
- `disable_scope_strip` 是**移除护栏**的动作（它会换掉整个候选池），**永不作默认**：
  只剩它时 `default_id=null`，执行它也算**偏离**，必须 `--why`。
- 想偏离默认：**先模拟，再 `act --why`**。
  1. `python -m ragbox diagnose <tid> --simulate <你要选的那个 action> --json`
  2. 把「谁进谁出」写进 `--why`（照抄输出）：
     - `simulable=true` ⇒ **至少一个前→后数字**，且必须取自 `simulation` 段：
       池用 `baseline.n_kept → simulated.n_kept`；词用
       `terms[].n_pool_before → n_pool_after`；文档用 `docs[].before → after`
       （可再点名 `entered` / `left`）。不要自己另算。例：`池 13→15`、`codex 4→0`。
     - `simulable=false` ⇒ 照抄 `simulation.reason` 的原文
       （如「要生成模型或完整重跑，检索层模拟不了」）。
  3. 再 `act`。
     - `--simulate` 的代价：1 次嵌入、0 生成、0 写盘。
     - `act` 本身的代价看动作 JSON 里的 `why`；`kind=ask` 会生成并写一条新 trace。
       ⚠️ 动作里的 `why` 是**框架给的代价说明**，命令行的 `--why` 是**你的偏离理由**：
       同名不同物。
  - 只写「会变差」「会丢上下文」而**没有数字** ⇒ 视为未审计
    （`--why` 是自由文本，程序拦不住它的内容，这条靠自证）。
  - 「算不算审计」由**人/审计者**判定；程序只保证你有没有写 `--why`。
  - `--why` 本身仍是硬门槛：**不写会被拒绝（rc=2）**。
- 偏离的判定是机械的：`action_id != default_id`。
  `default_id=null` 时，**任何**动作 id 都不等于它 ⇒ 执行任何动作都算偏离。
- `--dry-run` 只保证不 spawn、不写台账；它**也不是一次真跑**，
  不计入任何「最多 N 次 act」的预算。
  **偏离的 `--why` 门槛在 dry-run 之前**，所以偏离动作即使只想 dry-run，也要写 `--why`。
- 拿不准就先 `act --dry-run --json` 看 `argv`；它**不 spawn、不写台账**。

## 二、退出码

| rc | 含义 | 你该做什么 |
|---|---|---|
| 0 | 子进程成功 | 读 `child.trace_id`，回到 ② |
| 1 | 无 trace / 无此动作 / **子进程失败** | **不要自己重试**；交给人。人修好环境后可对**同一源 trace** 重新 `act`（源 trace 不变）。⚠️ `target_trace_id` 只是**预分配的名字**，失败时可能并不存在 |
| 2 | 参数错误 / 偏离默认没写 `--why` | 修正调用，不要重试原样 |
| 3 | 被急停（STOP 哨兵） | **不要绕开**；等人清哨兵 |

`act --json` 的四个字段别混：

| 情形 | `ok` | `exit_code` | `spawned` | `child_rc` |
|---|---|---|---|---|
| 子进程成功 | true | 0 | true | 0 |
| 子进程失败 / 子进程被急停 | true | 子进程 rc（常见 1；急停为 3） | true | 同 `exit_code` |
| act 自己拒绝或未能启动（无 trace / 无此动作 / 偏离没写 `--why` / spawn 失败） | false | 1 / 2 | false | null |
| act 预检命中 STOP | false | 3 | false | null |
| `--dry-run` | true | 0 | false | null |

- shell 看到的**进程退出码等于 `exit_code`**。
- `ok` 只表示 act **接受并启动**了这条命令；`ok=true` 不代表子进程成功。
- **分支一律以 `exit_code` 为准**。

## 三、允许与禁止

**允许**：

- `report` / `traces` / `diagnose`（只读、零模型、零写盘）；
- `show <tid>`：打印事件时间线（`hits` / `after` 只显示前 `--head` 条，默认 5；
  其它字段截断 200 字符）；`show <tid> --json` 给完整事件。只供人读，不参与决策；
- `diagnose --simulate <action_id>`（只嵌入 1 次、零生成、零写盘）；
- `act`（白名单执行）；`act --dry-run`。

> 只有在**打算偏离默认**、或你要判断「池里是不是缺词」时，才需要跑 `diagnose`；
> 默认路径**不需要**额外诊断。它只报「这个词语料里有几块、你当前池里有几块」，不给建议。

**禁止**：

- 绕过 `act` 直接跑 `ragbox ask ...`（包括换一个问题、改问题文本），或代替人定 gold；
  `act` 触发的 `kind=ask` 是**正门**：它跑的是框架从原 trace 派生的那个问题，
  不是你另起的问题。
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
6. **文件编码**：本文件是 UTF-8（**无 BOM**）。终端按 GBK 解码会花屏，
   但内容没有损坏；请按 UTF-8 读。

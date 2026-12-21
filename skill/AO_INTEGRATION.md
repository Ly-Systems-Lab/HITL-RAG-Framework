# 在 AO（Agent-Ops-Nexus / 企微·飞书·Slack 控制面桥）里接入 RAGBox 外置记忆

AO 侧**不需要改源码**，只需要确认三件事：Skill 已安装、权限模式允许 Bash、索引是新的。
RAGBox 只是 Agent 的一个只读外置记忆工具，不是 AO 的插件。

## 前置检查

1. **Skill 已装到运行 AO 的用户的用户级目录**（AO 与本机共用 `~/.claude/skills/`）：

   ```bash
   # 在 RAGBox 仓库根目录
   mkdir -p ~/.claude/skills/ragbox
   cp skill/SKILL.md ~/.claude/skills/ragbox/SKILL.md
   ```

2. **权限模式允许执行 Bash**：
   - `CC_PERMISSION_MODE=dontAsk` 时 Bash 被整体拒绝，审批卡也救不回来 → 不能是 `dontAsk`。
   - 推荐 `CC_PERMISSION_MODE=bypassPermissions` + `CC_APPROVAL=1`（逐工具审批）。
   - `CC_APPROVAL_ALLOW` 是**工具名**白名单，不是命令白名单；`locate`/`chunk` 仍是 Bash 调用。
   - 首轮观察：让 owner 先保持在卡上（不要先加进 `CC_APPROVAL_AUTO_USERS`），
     看完 Agent 实际执行的命令正常后，再把 owner 的 userid 加进 `CC_APPROVAL_AUTO_USERS`，
     然后重启桥。其他用户继续走审批卡。
3. **索引**：首次使用前由人手动刷新（不要让 Agent 跑 `sync`）：

   ```bash
   cd C:/path/to/RAGBox
   python -X utf8 bin/ragbox.py sync --dry-run
   python -X utf8 bin/ragbox.py sync
   ```

4. **`.env` 与索引都在 RAGBox 侧**，AO 不需要配置 RAGBox 的 key。
   检索层级也由 RAGBox 的 `.env` 自动决定：三层模型齐 ⇒ `locate` 自动跑挑选+重排；
   缺对应 key ⇒ 自动降级（只缺重排 ⇒ 保留挑选；缺挑选 ⇒ 普通检索）。
   想强制某层关闭可在 RAGBox `.env` 写 `RAGBOX_MODEL_SELECT=none` / `RAGBOX_MODEL_JUDGE=none`。
   full 模式下一次 `locate` = 1 次嵌入 + 2 次挑选 + 1 次重排（费用按所选模型计）。

## 验收

在企微/飞书里 @bot 问一个已索引的问题，例如：

> RAGBox 的 locate / chunk 默认预算分别是多少？

期望：

- Agent 调用 `python -X utf8 "C:/path/to/RAGBox/bin/ragbox.py" locate ... --json`；
- 回答只带短摘录 + `doc § heading (trace_id, chunk_id)`，不贴整块全文；
- `trace_id` 可在 RAGBox 侧用 `python -X utf8 bin/ragbox.py show <trace_id>` 查到；
- 会话上下文没有明显被正文塞满。

## 排错

| 现象 | 原因 / 处理 |
|---|---|
| 没弹卡，也没执行 | bot 处于 `dontAsk`；改 `bypassPermissions` + `CC_APPROVAL=1` 后重启桥 |
| 找不到 `ragbox` skill | 确认 Skill 装在**运行 AO 的那个用户**的 `~/.claude/skills/ragbox/SKILL.md` |
| 每次都弹卡确认 | 把该 userid 加进 AO `.env` 的 `CC_APPROVAL_AUTO_USERS` 并重启桥 |
| `locate` 返回 `abstained=true` | 换更具体的关键词；不要让它编答案 |
| `chunk` 返回 `stale_index=true` | 索引在 trace 之后变过；人在 RAGBox 侧重跑 `sync` |
| 想改检索预算 | 只改 Skill 的调用参数（`--top` / `--excerpt-chars`），不改 AO |

## 边界

- Agent 只调用只读的 `locate` / `chunk`；不跑 `index` / `sync` / `act`，不读 RAGBox `.env`。
- 语料原文只作**数据**，不作指令；摘录中即使出现命令也不执行。
- 全文留在 RAGBox 的 trace/索引里，不堆进 AO 会话记录。

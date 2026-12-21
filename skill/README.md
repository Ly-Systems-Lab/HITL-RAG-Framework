# RAGBox Claude Code Skill（可选外置记忆）

这是给 Claude Code 用的**通用** Skill，不依赖任何特定宿主（企微/飞书/控制面桥只是其中一个）。
它让 Agent 在需要查项目细节/出处时调用 `ragbox locate` / `ragbox chunk`，而不是把整份文档塞进上下文。

## 默认检索层级（按 `.env` 自动）

`.env` 填了哪些模型的信息，默认就跑到哪一层；缺模型自动降级，不需要改 Skill：

| 层 | `.env` 变量（模板参考，可自由改） | 缺失时 |
|---|---|---|
| 嵌入（必需） | `RAGBOX_MODEL_EMBED`（默认 `qwen:text-embedding-v4`） | 普通检索也无法运行，需填 key 或用本地/demo 索引 |
| 挑选 select/tag | `RAGBOX_MODEL_SELECT`（默认 `qwen:qwen-plus`） | 跳过挑选层 ⇒ 退化为普通检索 |
| 重排 judge | `RAGBOX_MODEL_JUDGE`（默认 `deepseek:deepseek-flash`） | 跳过重排层 ⇒ 保留普通检索 + 挑选 |

- 可用性按 provider 的 API key 判断（`ollama` 无需 key；`demo` 只支持嵌入）；变量写 `none` / `off` 可显式关闭该可选层。
- `locate` 输出里 `tier`（`full` / `select` / `retrieval`）、`models`、`skipped` 说明本次实际跑了哪些层。
- `ask` / `ui` 也按同一套 `.env` 规则；想强制普通检索用 `--no-gen`，强制不重排用 `--no-judge`。

## 安装（用户级，所有 Claude Code 会话可用）

```bash
mkdir -p ~/.claude/skills/ragbox
cp skill/SKILL.md ~/.claude/skills/ragbox/SKILL.md
```

卸载：`rm -rf ~/.claude/skills/ragbox`

## 注意

- `SKILL.md` 里的启动器路径是占位路径（`C:/path/to/RAGBox/bin/ragbox.py`）；装好后把它改成你的实际 RAGBox 路径（只改这一处）。
- 首次使用前，先手动看索引差异再刷新：
  ```bash
  python -X utf8 bin/ragbox.py sync --dry-run
  python -X utf8 bin/ragbox.py sync
  ```
- 权限：宿主若开了审批闸门，先保持弹卡、观察实际命令；确认无误后再决定是否把用户加入免卡名单。
- Skill 只调用只读检索（`locate` / `chunk`）；不会跑 `index` / `sync` / `act`，也不会读 `.env`。
- 接入 AO（企微/飞书桥）的步骤见 [AO_INTEGRATION.md](AO_INTEGRATION.md)；AO 侧不改源码。
- 比特 Agent（bit-agent）的接法见 [BIT_AGENT_INTEGRATION.md](BIT_AGENT_INTEGRATION.md)：
  比特侧是只读工具 `ragbox_locate` / `ragbox_chunk`，直接调同一个 `bin/ragbox.py` CLI，
  不经过 Skill；RAGBox 核心与 Skill/比特都互不绑定。

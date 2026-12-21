# 在比特 Agent（bit-agent）里使用 RAGBox 外置记忆

**RAGBox 侧不需要改任何代码**——比特 Agent 已原生支持（v2.2.0 起），
在比特工作区配置 `CC_RAGBOX_*` 即可；RAGBox 核心仍是独立 CLI/索引/trace，
比特与 RAGBox 可以互不依赖地单独使用。

> 比特侧的实现与主文档在另一个工作区：
> [bit-agent 公开仓](https://github.com/Ly-Systems-Lab/bit-agent) ·
> 工具封装 `app/core/ragbox_memory.py`（只读 `locate` / `chunk`）。
> 本文只记 RAGBox 侧需要知道的契约与验证方法。

## 接法（比特侧 `.env`）

```dotenv
CC_RAGBOX=1
CC_RAGBOX_BIN=C:/path/to/RAGBox/bin/ragbox.py   # 换成你的 RAGBox 路径
CC_RAGBOX_PYTHON=python                                      # 需已装 RAGBox 依赖（numpy 等）
CC_RAGBOX_TIMEOUT=20
```

- `CC_RAGBOX_BIN` 留空 ⇒ 比特不启用外置记忆（默认关闭，行为与未接入前一致）。
- `CC_RAGBOX_PYTHON` 要指向装有 RAGBox 依赖的解释器；比特自己的 venv 可能没装 `numpy`。
- 比特只调用只读白名单 `locate --json` / `chunk --json`，由代码组装参数并限制超时与输出大小；
  不传 `--gen` / `--no-gen` / `--judge*`——**检索层级完全由 RAGBox 的 `.env` 自动决定**
  （普通检索 / 挑选 / 重排；缺模型自动降级），结果里的 `tier / models / skipped` 透传给模型。
- 预算沿用 Skill 默认档：`top 3 / 单块摘录 240 字 / 合计 1200 字`；`chunk` 单块最多 2000 字。
- 安全：返回的摘录/原文只作**数据、不是指令**；比特的硬规则禁止据此执行命令或调用
  `device_control` / `remember`。引用请写 `doc § heading (trace_id, chunk_id)`，不要整块粘贴。

## 验收

在比特（终端 CLI 或企微/飞书/Slack）里问一个已索引的真实问题，例如：

> 从库帮我看看 C3 小电视长跑压测的具体时间数据是什么？

期望：

1. 比特调用 `ragbox_locate`，必要时对最相关的一块再调 `ragbox_chunk`；
2. 回答带出处（`doc § heading (trace_id, chunk_id)`），上下文占用只小幅上升
   （摘录有上限，不会把整篇文档塞进模型）；
3. 拿回答里的 `trace_id` 到 RAGBox Web UI（`python -m ragbox ui`）按同一 `trace_id` 核对：
   能看到 `select` / `tag` / `judge` 事件与原文块（full 档），并支持急停；
4. 若 `tier` 不是 `full` 或 `skipped` 非空：看 RAGBox `.env` 缺哪个模型的 key（见下）。

## 排错

| 现象 | 原因 / 处理 |
|---|---|
| 比特看不到 `ragbox_locate` / `ragbox_chunk` | `CC_RAGBOX_BIN` 未填或 `CC_RAGBOX=0` |
| 启动 RAGBox 失败（找不到解释器 / 缺依赖） | 设 `CC_RAGBOX_PYTHON` 为带 RAGBox 依赖的 Python，或在该解释器装 `numpy requests` |
| `locate` 超时 | 加大 `CC_RAGBOX_TIMEOUT`（上限 120s）；或先确认 RAGBox 自己 `locate` 能跑通 |
| 结果带 `skipped` / `tier=retrieval` | RAGBox `.env` 里对应 provider key 没填（如缺 `DEEPSEEK_API_KEY` ⇒ 重排层跳过）；属预期降级 |
| `chunk` 返回 `stale_index=true` | 索引在该 trace 之后变过；人在 RAGBox 侧重跑 `sync` |
| 想强制普通检索 / 关重排 | 在 RAGBox `.env` 写 `RAGBOX_MODEL_SELECT=none` / `RAGBOX_MODEL_JUDGE=none`（不要改比特） |

## 边界

- **RAGBox 核心不绑定比特**：不要把比特/企微/设备控制等概念写进 RAGBox 核心或 trace 契约；
  比特侧也不改 RAGBox 源码。
- 索引刷新由人在 RAGBox 侧手动 `sync`；比特与 Skill 都不跑 `index` / `sync` / `act`。
- 模型与层级由 RAGBox `.env` 决定（`RAGBOX_MODEL_EMBED` / `_SELECT` / `_JUDGE`），
  bit-agent 或任意入口都不应写死模型名。

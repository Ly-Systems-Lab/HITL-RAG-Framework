<p align="center">
  <img src="assets/banner.jpg" alt="HITL RAG Framework" width="100%">
</p>

<h1 align="center">HITL RAG Framework</h1>

<p align="center"><b>人机协同式、渐进式检索框架</b>（工作名 <b>RAGBox</b>）</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white">
  <a href="https://github.com/Ly-Systems-Lab/HITL-RAG-Framework/releases/tag/v1.2.0"><img alt="Version 1.2.0" title="v1.2.0" src="https://img.shields.io/badge/version-1.2.0-0A7EA4?style=flat-square"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" title="代码许可：Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-2E7D32?style=flat-square"></a>
  <a href="requirements.txt"><img alt="Dependencies: 2" title="依赖：numpy + requests" src="https://img.shields.io/badge/dependencies-2-lightgrey?style=flat-square"></a>
  <a href="#60-秒跑通零-api-key"><img alt="Demo: zero API key" title="60 秒跑通（零 API key）" src="https://img.shields.io/badge/demo-zero%20API%20key-brightgreen?style=flat-square"></a>
  <a href="#本地-web-ui-v11"><img alt="Network: 127.0.0.1 only" title="本地 Web UI：只绑回环" src="https://img.shields.io/badge/network-127.0.0.1%20only-6A1B9A?style=flat-square"></a>
</p>

> **v1.2**：在 v1.1 的 CLI + 本地 Web UI 之上，加了一层**操作员参考契约**：
> 外部 agent 只按 `next_actions` 按钮，偏离默认必须先模拟、再写理由。
> 不建账号、不连第三方服务；模型调用只走你自己配的那几家。

## 为什么做这个

因为传统的 RAG 就像一个**黑盒**：答错了，你只能盲猜——是 Embedding 没召回，还是大模型自己编的？

本框架的核心目的就是**把黑盒砸碎**：通过分层漏斗，让你精准定位问题出在——

- **没搜到**（检索失败），
- **搜到了没用对**（挑选失败），
- 还是**语料里压根没写**（覆盖缺口）。

不是又一个「能问答的知识库」，而是让**检索过程可见**的框架：每次答错，都能回答「错在哪一步」。

## 它其实是一个外置记忆大脑

除了「答错能归因」，它还有一个更日常的用法：**当外置记忆**。

人同时推进多个项目时，很难长期记住每个项目的具体数字和细节，也没必要背。
真正留在脑子里的是「印象」——那个数大概在哪份文档、哪次记录里。
RAGBox 把这层印象变成可执行的定位：给一句话，它把原文块逐字取出来，
你顺着 trace 回到出处，自己读、自己判断。

对 AI Agent 也一样。上下文和 memory 文件有上限，快满时不必把细节全塞进去；
留一个「去哪找」的索引，把省下来的空间留给更值得判断的事。
这也是我们自己每天在用的方式，不是演示。

一句话：**它不是替你记住，而是让你在需要时快速回到原文。**

## 给 Agent 用（可选）：外置记忆协议

RAGBox 可以完全独立使用；反过来，任何能执行 CLI 的 Agent 也可以把它当**只读外置记忆**：

```bash
# 返回指针 + 有上限的摘录 + trace_id，不生成答案（demo 零 key 演示）
python -m ragbox locate "Agent 之间为什么不能直接通信" --embed demo:hash --min-sim -1 --json
# 需要原文时按 chunk_id 再取一块
python -m ragbox chunk <trace_id> <chunk_id> --json
```

- 默认预算：`top 3 / 单块摘录 240 字 / 摘录合计 1200 字`；`chunk` 单块最多 2000 字；
  摘录永远是语料原文前缀，全文留在 trace / 索引里，Agent 不再被整篇文档塞满上下文。
- 默认按 `.env` 自动选层：嵌入 → 挑选（`--gen`）→ 重排（`--judge`）；缺哪个模型的 key 就自动跳过哪层
  （缺重排 ⇒ 保留挑选；缺挑选 ⇒ 普通检索）。模型可用 `RAGBOX_MODEL_EMBED / _SELECT / _JUDGE` 覆盖；
  `locate` 输出的 `tier / models / skipped` 写明本次实际层级与降级原因。
- **Claude Code**：把 `skill/SKILL.md`（及同目录文档）复制到 `~/.claude/skills/ragbox/`，
  再把其中的 `C:/path/to/RAGBox/bin/ragbox.py` 改成你的实际路径（只改这一处）。
- **其他 Agent（可选入口，均不绑定 RAGBox 核心）**：
  - [AO / Agent-Ops-Nexus](https://github.com/Ly-Systems-Lab/Agent-Ops-Nexus)（企微 / 飞书 / Slack 控制面）：
    Claude Code 会话经同一 Skill 调用，AO 侧无需改源码，见 `skill/AO_INTEGRATION.md`；
  - [比特 Agent / bit-agent](https://github.com/Ly-Systems-Lab/bit-agent)（本地优先 AI 伙伴）：
    配置 `CC_RAGBOX_BIN` 后以只读工具 `ragbox_locate` / `ragbox_chunk` 调同一 CLI，
    见 `skill/BIT_AGENT_INTEGRATION.md`；
  - 任意其他 Agent：直接调 `locate` / `chunk --json` 即可，见 `skill/README.md`。
- **RAGBox 核心、索引与 trace 不依赖任何 Agent 或平台**：入口可替换、可删除；
  模型与层级只由 RAGBox 自己的 `.env` 决定。

---

## 60 秒跑通（零 API key）

需要 Python ≥ 3.10，然后：

```bash
pip install -r requirements.txt

# 1) 建索引（demo 语料，确定性哈希嵌入，不联网）
python -m ragbox index --embed demo:hash --corpus projects

# 2) 提问（demo 嵌入下只做普通检索、不生成；真实模型按 .env 自动选层）
python -m ragbox ask "Agent 之间为什么不能直接通信" --embed demo:hash --min-sim -1

# 3) 用上一步打印的 trace id，手动补词（零模型）
python -m ragbox bridge t-YYYYMMDD-HHMMSS-XXXX --terms "星形拓扑"

# 4) 可选：本地 Web UI（只绑 127.0.0.1；--no-gen --no-judge = 零模型）
python -m ragbox ui --embed demo:hash --min-sim -1 --no-gen --no-judge --open
```

全程不调用任何模型、不需要任何 key。索引和 trace 落在本仓库的 `data/`（已 gitignore）。

`--min-sim` 的绝对值**随嵌入器变**，`demo:hash` 下用 `-1`（关闭阈值）；
换回 API 嵌入时要重新标定。

---

## 它和普通 RAG 有什么不同

| 普通 RAG | 本框架 |
|---|---|
| 一个问题 → 一次检索 → 一个答案 | 一个问题 → **逐级检索**，每级都留痕 |
| 答错时只能猜 | 错误能归因到**阶段**：检索 / 挑选 / 覆盖 |
| 缺词就换模型重试 | **词汇桥**：把「用户没说的词」补进检索，零模型 |
| 人工判断「没找到」 | 机械候选 + 证据闸：**L2a 必须带逐字证据，L2b 必须带已查词** |

检索的四层（从上到下，越来越贵）：

- **L0**：答案就在刚才那批结果里 → 直接从篮子里挑；
- **L1 词汇桥**：语料里有这个词、你的问法没带 → 手动补词，每个词独立检索；
- **L2a**：有相关内容、但没有这句话的明确表述 → 必须给**逐字证据块**；
- **L2b**：换词也找不到 → 必须列出**已查词**；只有到这一步才建议补语料。

> **模型只是过滤器，不是作者。** 它只做三件事：把问题转述成贴近语料的查询、
> 从检索结果里挑块、给挑中的块打固定标签。展示的正文是**语料原文逐字**。

---

## 你会看到什么

一次 `ask` 会打印「漏斗」——全库多少块 → 检索进池多少 → 预算装下多少 → 挑中多少，
以及每一步丢没丢东西。同一条 trace 可以用 `bridge` 继续追词，不用重跑。

```text
【漏斗】全库 62 块
 ① 检索   vector 8 + bm25 8 → 融合并集 10 块
 ② 范围词 未触发（宽池 22 块；饱和词 agent）
 ③ 预算   8000 字 → 装下 10 块（2695 字，34%），丢 0 块
 ④ 挑中   未做选择步（未提供筛选模型）
 ⇒ 结构上丢过东西的步骤：（无）
```

---

## 界面

下面两张是用**我们自己的语料库**跑的实况，不是预置 demo 语料——换语料只需要改一份映射表：

<table>
  <tr>
    <td width="50%"><a href="assets/ui-01.png"><img src="assets/ui-01.png" alt="检索与漏斗"></a></td>
    <td width="50%"><a href="assets/ui-02.png"><img src="assets/ui-02.png" alt="选择与判读"></a></td>
  </tr>
  <tr>
    <td><sub>一次真实检索：左边是历史 trace，右边是漏斗——从全库到进池再到挑中，每一步丢没丢东西都写出来。</sub></td>
    <td><sub>选择与判读：模型只负责挑块和排序，展示的正文仍是语料原文逐字；底部说明为什么没有更多按钮。</sub></td>
  </tr>
</table>

---

## 本地 Web UI（v1.1）

```bash
python -m ragbox ui --embed qwen:text-embedding-v4 --gen qwen:qwen-plus --open

# 只检索、不调生成模型（零模型，零 key）：
python -m ragbox ui --embed demo:hash --min-sim -1 --no-gen --no-judge
```

- **只绑 `127.0.0.1`**：传 `--host 0.0.0.0` 会直接拒绝启动；每页一个随机 token，
  并校验 Host / Origin。没有账号、没有云同步。
- 左侧是历史 trace，右侧是这一次的**漏斗**。候选池默认折叠，点任一块看**全文** ——
  正文按 `chunk_id` 从**当前索引**读取（不是 trace 冻结的原文，页面上有标注）。
- 「下一步」按钮由 trace **机械派生**：加预算 / 加 k / 加选择器 / 跑判读 / 重跑。
  重跑类动作会按原 trace 的 `gen_spec` 决定是否调模型；「加选择器」「跑判读」
  一定会多一次模型调用。拿不准时先看动作的 `why`。
- **急停是框架级的**：先写停止哨兵，宽限期过了才终止进程。被停的运行仍会留下
  **合法前缀**的 trace（已发事件逐字不变），末尾追加一条 `stop` 事件。
  硬停会记进 `data/webui/hardstops.jsonl`，**不会伪造 trace 事件**。
- Web UI 默认带**有限预算**：60 步 / 50 万 token / 600 秒（命令行可改）。
- 判读（后置一次模型调用）的结果写在 `data/judges/<trace_id>.json`，
  **trace 本身不改** —— 那次运行的记录，与事后谁看过它是两件事。

> ⚠️ UI 自己不外传任何东西，但**问题与你选中的块会发给你配置的模型**
> （嵌入 / 挑选 / 判读）。想完全不外发：嵌入、生成、判读都换成 Ollama，
> 或者加 `--no-gen --no-judge`（只检索）。

---

## 操作员契约（v1.2）

v1.2 把「下一步按哪个按钮」抽成一份给外部 agent 的参考契约：
[OPERATOR.md](OPERATOR.md)。操作员只决定动作，不决定问题、备注或 gold。

```bash
# 看一条 trace 的下一步（纯机械派生，零模型）
python -m ragbox report <tid> --json

# 按默认动作执行（默认动作免 --why；偏离默认要写 --why）
python -m ragbox act <tid> <action_id> --json

# 偏离前先看「换这个动作谁进谁出」（1 次嵌入、0 生成、0 写盘）
python -m ragbox diagnose <tid> --simulate <action_id> --json
```

- `act` 自己零模型；只白名单执行 `next_actions` 里的动作，argv 由框架派生；
- 每次真跑落 `data/operator/decisions.jsonl`（append-only）；
- 退出码 0/1/2/3；偏离默认不写 `--why` 会被拒绝（rc=2）；
- 契约要求偏离前先 `--simulate`，把「谁进谁出」的数字写进 `--why`；
  算不算审计由人/审计者判定，程序只保证有没有写；
- 完整边界与已知限制见 [OPERATOR.md](OPERATOR.md) 第六节。

---

## 用你自己的语料

1. 把 `corpus_map.example.json` 复制成 `corpus_map.json`；
2. 填 `projects` 里的 `path`（目录名必须等于项目 id）；
3. `python -m ragbox index --embed <embedder> --corpus projects`。

映射表路径也可以用环境变量指定：`RAGBOX_CORPUS_MAP=/path/to/map.json`。
数据目录想放到别处：`RAGBOX_HOME=/path/to/home`。

> 没有 `corpus_map.json` 时，框架会回退到 `demo/corpus_map.json` —— 所以新 clone 零配置可跑。

要用真实嵌入与生成（会联网、要花钱）：

```bash
cp .env.example .env        # 填 DASHSCOPE_API_KEY / DEEPSEEK_API_KEY 等
python -m ragbox index --embed qwen:text-embedding-v4 --corpus projects
python -m ragbox ask "你的问题" --embed qwen:text-embedding-v4 --gen qwen:qwen-plus
```

本机 [Ollama](https://ollama.com/) 也可以，完全离线：`--embed ollama:bge-m3 --gen ollama:qwen2.5:7b-instruct`。

---

## 边界（v1.2 仍然不做）

- **没有远程访问 / 认证 / 多用户**：Web UI 只绑本机回环地址；
- **不做 SSE / WebSocket**：轮询够用；
- **不做断点续跑 / 聊天历史**：停了就按原问题重跑；
- **没有 pip 安装包**：从仓库根 `python -m ragbox` 运行；
- **没有评测集**：仓库不附带 gold；评测方法见项目内的判据文档（不随包发布）；
- **不做「自动补语料」**：L2b 之后只**建议**，由人决定；
- **不替人提问、不替人定 gold**：提问 / 备注 / 答案标准始终由人掌握；
  操作员（`act`）只能按 `next_actions` 执行动作，偏离默认必须写 `--why`；
- **不随包发布设计与评测档案**：代码注释里出现的 `eval/...` 路径属于内部判据档案，
  本仓库不包含它们。

---

## 目录

```text
OPERATOR.md          操作员参考契约（v1.2）
ragbox/              框架（检索、词汇桥、trace、报告、操作员执行器）
  providers/         嵌入/生成器；demo.py 是离线哈希嵌入
  static/            本地 Web UI（原生 JS，无构建、无 CDN）
bin/ragbox.py        启动器：不依赖 cwd / PYTHONPATH（给 Skill / 外部 Agent 调用）
skill/               通用 Claude Code Skill + AO / 比特 Agent 接入说明
corpus.py            语料映射表加载（路径/记忆根/排除项）
corpus_map.example.json
demo/                离线 demo：6 篇语料 + 映射表 + 署名
tests/               自包含测试（零 key）
```

---

## 许可

本项目采用**双许可**模式：

- **代码**：`ragbox/` 及根目录下的 Python 脚本（`corpus.py` 等）采用 **Apache License 2.0**，
  见 [LICENSE](LICENSE)。
- **文档与 demo**：`demo/` 下的语料与说明文字、`assets/` 下的宣传图、`OPERATOR.md`、
  以及本 README 等说明性文档采用 **CC BY 4.0**，见 [LICENSE-DOCS.md](LICENSE-DOCS.md)。

其中 `demo/agent-ops/` 的 6 篇语料来自
[Agent-Ops-Architecture](https://github.com/Ly-Systems-Lab/Agent-Ops-Architecture)，
同样以 CC BY 4.0 授权，署名见 [demo/ATTRIBUTION.md](demo/ATTRIBUTION.md)。
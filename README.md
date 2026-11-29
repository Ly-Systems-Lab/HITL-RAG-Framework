<p align="center">
  <img src="assets/banner.jpg" alt="HITL RAG Framework" width="100%">
</p>

<h1 align="center">HITL RAG Framework</h1>

<p align="center"><b>人机协同式、渐进式检索框架</b>（工作名 <b>RAGBox</b>）</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white">
  <a href="https://github.com/Ly-Systems-Lab/HITL-RAG-Framework/releases/tag/v1.1.0"><img alt="Version 1.1.0" title="v1.1.0" src="https://img.shields.io/badge/version-1.1.0-0A7EA4?style=flat-square"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" title="代码许可：Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-2E7D32?style=flat-square"></a>
  <a href="requirements.txt"><img alt="Dependencies: 2" title="依赖：numpy + requests" src="https://img.shields.io/badge/dependencies-2-lightgrey?style=flat-square"></a>
  <a href="#60-秒跑通零-api-key"><img alt="Demo: zero API key" title="60 秒跑通（零 API key）" src="https://img.shields.io/badge/demo-zero%20API%20key-brightgreen?style=flat-square"></a>
  <a href="#本地-web-ui-v11"><img alt="Network: 127.0.0.1 only" title="本地 Web UI：只绑回环" src="https://img.shields.io/badge/network-127.0.0.1%20only-6A1B9A?style=flat-square"></a>
</p>

> **v1.1**：CLI + 一个只绑定本机的轻量 Web UI —— 看 trace、提问、按急停。
> 不建账号、不连第三方服务；模型调用只走你自己配的那几家。

## 为什么做这个

因为传统的 RAG 就像一个**黑盒**：答错了，你只能盲猜——是 Embedding 没召回，还是大模型自己编的？

本框架的核心目的就是**把黑盒砸碎**：通过分层漏斗，让你精准定位问题出在——

- **没搜到**（检索失败），
- **搜到了没用对**（挑选失败），
- 还是**语料里压根没写**（覆盖缺口）。

不是又一个「能问答的知识库」，而是让**检索过程可见**的框架：每次答错，都能回答「错在哪一步」。

---

## 60 秒跑通（零 API key）

需要 Python ≥ 3.10，然后：

```bash
pip install -r requirements.txt

# 1) 建索引（demo 语料，确定性哈希嵌入，不联网）
python -m ragbox index --embed demo:hash --corpus projects

# 2) 提问（不带 --gen = 只检索、不生成）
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
  其中「加选择器」「跑判读」会**实际调用模型**（重跑会多一次选择或判读）。
- **急停是框架级的**：先写停止哨兵，宽限期过了才终止进程。被停的运行仍会留下
  **合法前缀**的 trace（已发事件逐字不变），末尾追加一条 `stop` 事件。
  硬停会记进 `data/webui/hardstops.jsonl`，**不会伪造 trace 事件**。
- Web UI 默认带**有限预算**：60 步 / 50 万 token / 600 秒（命令行可改）。
- 判读（后置一次模型调用）的结果写在 `data/judges/<trace_id>.json`，
  **trace 本身不改** —— 那次运行的记录，与事后谁看过它是两件事。

> ⚠️ UI 自己不外传任何东西，但**问题与你选中的块会发给你配置的云模型**
> （嵌入 / 挑选 / 判读）。想完全不外发，把两者都换成 `ollama`。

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

## 边界（v1.1 明确没做的）

- **没有远程访问 / 认证 / 多用户**：Web UI 只绑本机回环地址；
- **不做 SSE / WebSocket**：轮询够用；
- **不做断点续跑 / 聊天历史**：停了就按原问题重跑；
- **没有 pip 安装包**：从仓库根 `python -m ragbox` 运行；
- **没有评测集**：仓库不附带 gold；评测方法见项目内的判据文档（不随包发布）；
- **不做「自动补语料」**：L2b 之后只**建议**，由人决定；
- **不替人提问、不替人定 gold**：提问 / 备注 / 答案标准始终由人掌握；
- **不随包发布设计与评测档案**：代码注释里出现的 `eval/...` 路径属于内部判据档案，
  本仓库不包含它们。

---

## 目录

```text
ragbox/              框架（检索、词汇桥、trace、报告）
  providers/         嵌入/生成器；demo.py 是离线哈希嵌入
  static/            本地 Web UI（原生 JS，无构建、无 CDN）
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
- **文档与 demo**：`demo/` 下的语料与说明文字、`assets/` 下的宣传图、以及本 README 等
  说明性文档采用 **CC BY 4.0**，见 [LICENSE-DOCS.md](LICENSE-DOCS.md)。

其中 `demo/agent-ops/` 的 6 篇语料来自
[Agent-Ops-Architecture](https://github.com/Ly-Systems-Lab/Agent-Ops-Architecture)，
同样以 CC BY 4.0 授权，署名见 [demo/ATTRIBUTION.md](demo/ATTRIBUTION.md)。
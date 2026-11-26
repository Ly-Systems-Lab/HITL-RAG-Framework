# HITL RAG Framework

**人机协同式、渐进式检索框架**（工作名 **RAGBox**）。

> 首版是 CLI（v0.1）。Web UI 不在本版本内。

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

## 边界（v0.1 明确没做的）

- **没有 Web UI**：只有 CLI 与 trace；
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
- **文档与 demo**：`demo/` 下的语料与说明文字、以及本 README 等说明性文档采用 **CC BY 4.0**，
  见 [LICENSE-DOCS.md](LICENSE-DOCS.md)。

其中 `demo/agent-ops/` 的 6 篇语料来自
[Agent-Ops-Architecture](https://github.com/Ly-Systems-Lab/Agent-Ops-Architecture)，
同样以 CC BY 4.0 授权，署名见 [demo/ATTRIBUTION.md](demo/ATTRIBUTION.md)。
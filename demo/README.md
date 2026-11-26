# 离线 demo

不配任何 API key，跑通 `索引 → 提问 → 词汇桥` 三步。
嵌入用 `demo:hash`（确定性 sha1 哈希，零网络）；`ask` 不带 `--gen`，所以**全程不调用模型**。

```bash
# 0)（可选）映射表：仓库根没有 corpus_map.json 时会自动用 demo/corpus_map.json。
#    如果你的根目录已有自己的语料映射表，就用环境变量指回 demo：
#    PowerShell:  $env:RAGBOX_CORPUS_MAP="demo/corpus_map.json"
#    bash/zsh:     export RAGBOX_CORPUS_MAP=demo/corpus_map.json

# 1) 建索引
python -m ragbox index --embed demo:hash --corpus projects

# 2) 提问（不带 --gen = 只检索、不生成；--min-sim -1 因为哈希嵌入的相似度刻度不同）
python -m ragbox ask "Agent 之间为什么不能直接通信" --embed demo:hash --min-sim -1

# 3) 拿上一步打印的 trace id，走词汇桥（手动补词，零模型）
python -m ragbox bridge t-YYYYMMDD-HHMMSS-XXXX --terms "星形拓扑"
```

说明：

- `--corpus projects`：demo 只有这一个组件；映射表里 `default_corpus` 也是它，
  所以后面两步不用再写 `--corpus`，`bridge` 会从 trace 里自己找回。
- `--min-sim` 的绝对值**随 embedder 变**：换回 `qwen:text-embedding-v4` 时要重新标定。
- 索引和 trace 默认写在仓库的 `data/`；想放到别处就设 `RAGBOX_HOME`。
- 语料许可与来源见 [ATTRIBUTION.md](ATTRIBUTION.md)（CC BY 4.0）。
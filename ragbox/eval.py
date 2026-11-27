"""评测：把「能看见」变成「能量化」。

刻意选择：eval **只读 trace**，不碰 pipeline 的内部状态。
如果一场评测要越过 trace 去掏内部变量，那 trace 就不够用，
"trace 是稳定工件"也就成了空话。所有名次都从 gold / retrieve 事件里读。

评测分两半，分工明确：
  · **自动**：gold 名次 / k 需求 / 融合净效果 / 装配检验 —— 客观、可复现
  · **人工**：答案对不对 —— 只有你能判（报告留空列）
两半交叉才是阶段归因。只有自动那半，答不出"生成有没有出错"。

三个诊断量，按"哪个环节出错"排：
  k_min_to_enter  让 gold 进候选池所需的最小 k  → 检索环节
  fusion_delta    池内融合名次 − 单路最好全库名次 → 融合/重排环节（正数 = 融合拖后腿）
                  ⚠️ 跨层相减：见 GoldItem.fusion_delta docstring（两者都是"送出列表的槽位"才可比）
  in_context      gold 有没有真的进 prompt        → 装配环节
"""

from __future__ import annotations

import hashlib
import json

import re

import statistics
from dataclasses import dataclass, field
from pathlib import Path

from .trace import read_trace

GOLDSET = Path(__file__).resolve().parent.parent / "eval" / "goldset.jsonl"
REPORT = Path(__file__).resolve().parent.parent / "eval" / "report.md"


# 🔴 **哨兵：表示「取生产默认」**（2026-10-14 加）。
#    为什么不能直接用 `None`：`tie_gap=None` 是**合法真值 = 平分裁决【关】**，
#    与 `strip_scope=None`（= 取默认）**语义相反**。同一个 `None` 在相邻两个参数上
#    意思相反，就是 `§8Z9.3` 那个「两入口不等」的根子。
#    ⇒ 要表达「取默认」就得另起一个不会与真值撞车的对象。
_PROD_DEFAULT = object()


@dataclass
class GoldItem:
    id: str
    question: str
    gold: list[str] = field(default_factory=list)   # 允许一对多：答案常跨块
    expect: str = "answer"                          # "answer" | "abstain"
    note: str = ""
    author: str = ""
    # gold 是怎么找到的。这决定这道题能不能计入 recall。
    #   "literal"              在原文里字面定位 —— 与检索器无关，可信
    #   "retriever-assisted"   从检索器的候选里挑的 —— recall@k 会自我实现，必须单独看
    #   "cc-draft"             CC 起草的种子题
    provenance: str = ""
    # primary ⊆ gold：哪几块是【权威出处】而不是二手转述。
    # 实测动机（某题）：问"跨系统协作靠什么传递"，某份权威契约文档排 294~419 名，
    # 而"讲这件事"的复盘文档排第 1。若 gold 只有平铺列表，"命中任一"就把这个失败盖掉了。
    primary: list[str] = field(default_factory=list)
    # 🆕 P1 预注册 §4：gold 落在哪几个索引（机械派生）。缺省 `[]` = 老 goldset。
    scope: list[str] = field(default_factory=list)


def load_chunks(index_dir: Path) -> list[dict]:
    return json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))["chunks"]


# 用户很自然地会一次打几个词（"CPU，量化数据，压测"）。早先整个串当子串找，
# 必然 0 命中 —— 于是用户以为"语料里没有"，差一点记成假应弃答题。必须按词切。
_TERM_SPLIT = re.compile(r"[，,、;；/|\s]+")


def search_literal(chunks: list[dict], needle: str, limit: int = 12,
                   mode: str = "and") -> list[dict]:
    """跨全部语料的字面搜索 —— 标注 gold 的主路径。

    刻意不用检索器：用检索器的候选去挑 gold，recall@k 就变成"按定义 100%"，
    评测自己给自己打分，什么也测不出来。

    匹配范围 = **正文 + 文件名 + 标题路径**（三层都算字面匹配，仍无任何模型）。
    只搜正文是个真实踩过的坑（用户某次实测）：
      · 按文档名找文档，找到的是【提到它的地方】，不是它自己的块
        —— 因为一个块自己的正文里通常不写自己的文件名
      · 而"它就在某个项目里"是人类正常的记忆，工具不该看不见
    每条结果的 `where` 会记下**每个词命中在哪一层**，好让用户知道
    "它是靠文件名还是靠正文被匹配上的"（原文写法不同，可信度也不同）。

    多个词时按 mode 处理：and = 全部出现；or = 任一出现。
    ⚠️ OR 的排序口径见下方注释 —— 它是本模块最容易被想当然的一处。
    """
    terms = [t for t in _TERM_SPLIT.split(needle.strip().lower()) if t]
    if not terms:
        return []
    out = []
    for c in chunks:
        body = c["text"].lower()
        meta = f"{c.get('doc', '')}\n{c.get('heading_path', '')}".lower()
        where = {}
        for t in terms:
            if t in body:
                where[t] = "正文"
            elif t in meta:
                where[t] = "文件名/标题"
        if not where:
            continue
        if mode == "and" and len(where) < len(terms):
            continue
        pos = [body.find(t) for t, w in where.items() if w == "正文"]
        pos = [p for p in pos if p >= 0]
        if pos:
            first = min(pos)
            line = c["start_line"] + c["text"][:first].count("\n")
            snippet = " ".join(c["text"][max(0, first - 30):first + 110].split())
        else:                      # 只在文件名/标题里命中：没有正文位置可给
            line = c["start_line"]
            snippet = " ".join(c["text"][:120].split())
        out.append({"chunk_id": c["chunk_id"], "doc": c["doc"],
                    "heading_path": c.get("heading_path", ""), "line": line,
                    "snippet": snippet, "where": where,
                    "matched": len(where), "n_terms": len(terms),
                    "n_meta": sum(1 for w in where.values() if w != "正文")})
    # OR 模式按命中词数排 —— 否则候选是文档顺序，用户得自己在 8 条里挑。
    #
    # ⚠️ 待验证假设（**故意没有落地**，2026-10-03）：
    #   用户某次实测暴露：一次给 8 个词时，`对比/优化/量化/数据` 这种到处都有的词
    #   会占掉大半命中数，真正能定位的稀有词（`项目名`/`版本名`）只有一两个
    #   ⇒ 按个数排，命中 4 个常见词的块压过命中 2 个稀有词的块。
    #   当时**看起来**的解法是"改成按命中里最稀有的那个词排"。但 2×2 消融（那次的输入）
    #   显示它**没有净收益**：
    #       只正文 + 命中数      0/8 个目标文档进前 8   ← 修前原状
    #       只正文 + 稀有度      2/8
    #       正文+路径 + 命中数   7/8   ← 只靠"路径可见"就基本解决
    #       正文+路径 + 稀有度   6/8   ← 两个都上反而少 1 条
    #   而且它有两条实质代价：① 是"看到失败之后才想出来的规则"（本项目明令记为假设）；
    #   ② IDF 加权 ≈ BM25 的核心，会把标注工具推向"用检索器挑 gold"——
    #      而本工具的全部价值恰恰在于它**不是**检索器。
    #   ⇒ 先不落地。要重启这个方向，先扩样本（不能拿一道题当依据）。
    if mode == "or":
        out.sort(key=lambda r: -r["matched"])
    return out[:limit]


@dataclass
class Row:
    id: str
    question: str
    cos: float | None
    k_min_to_enter: int | None      # 检索环节：进池所需最小 k
    fused_rank: int | None          # 当前 k 下融合后的名次
    k_min_vector: int | None        # 完整名次（不截断）
    k_min_bm25: int | None
    in_context: bool                # 装配环节：真的进了 prompt 吗
    dropped_by_budget: bool
    n_gold: int
    trace_id: str
    k_min_primary: int | None = None   # 只看权威出处时，进池所需的最小 k
    primary_in_context: bool = False
    expect: str = "answer"
    top_sim: float | None = None
    answer: str = ""
    verdict: str = ""               # 人工列：留空待填 ✓ / ✗
    provenance: str = ""
    # ---- §2.1c 选择步 ----
    picked: list[int] = field(default_factory=list)   # 选择器挑中的块编号
    why: str = ""                                     # 模型那一行理解（不进正文）
    abstain_reason: str = ""
    out_of_range: list[int] = field(default_factory=list)
    sel_parsed: bool | None = None
    # 🆕 P1 预注册 §5.2：该题 gold 所在索引没被加载 ⇒ 结构性无解。
    # **不计入准确率分母**，也不许算成答错。
    not_covered: bool = False
    # 🆕 v1.1：这题被急停/预算打断 ⇒ **不计入任何分母**（它不是"答错"）。
    stopped: bool = False

    @property
    def fusion_delta(self) -> int | None:
        """正数 = 融合把 gold 排得比单路最好成绩还靠后（融合拖后腿）。

        ⚠️ 这是**两个不同层**的量相减，只因为两者都是「送给 LLM 那份列表里的槽位」
        才可比，写标签时必须点明各自来源，别都印成"池内 #N"：
          · `k_min_to_enter` = min(向量全库名次, BM25 全库名次)
            ⇒ 若走【最好那条单路】、窗口取 k，gold 落在第几个槽位（**全库名次**）
          · `fused_rank` = 池内（两路 top-k 并集）按 RRF 排完后的位置（**池内名次**）
        """
        if self.k_min_to_enter is None or self.fused_rank is None:
            return None
        return self.fused_rank - self.k_min_to_enter

    def label(self, k: int, cos_median: float | None) -> str:
        if self.expect == "abstain":
            return f"应弃答：top_sim={self.top_sim}"
        if self.k_min_to_enter is None:
            return "⚠️ gold 不在索引里"
        if self.k_min_to_enter > k:
            hint = ""
            if cos_median is not None and self.cos is not None:
                hint = ("　· cos 低于中位 ⇒ 疑**嵌入/措辞**"
                        if self.cos < cos_median else
                        "　· cos 高于中位 ⇒ 疑**排序**")
            return f"⛔ 未进池（需 k≥{self.k_min_to_enter}）{hint}"
        if not self.in_context:
            why = "被预算挤掉" if self.dropped_by_budget else "融合后被挤出窗口"
            return f"⛔ 未进上下文（{why}）"
        if self.fused_rank and self.fused_rank > 3:
            d = self.fusion_delta
            return (f"🔻 融合降级（单路最好 #{self.k_min_to_enter} → 融合后 #{self.fused_rank}，"
                    f"拖后腿 +{d}）")
        return "✅ 已进前 3 → 待人工判定答案对错"


def load_goldset(path: Path | None = None) -> list[GoldItem]:
    p = path or GOLDSET
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        d = json.loads(line)
        out.append(GoldItem(
            id=d["id"], question=d["question"],
            gold=d.get("gold", []), expect=d.get("expect", "answer"),
            note=d.get("note", ""), author=d.get("author", ""),
            provenance=d.get("provenance", ""), primary=d.get("primary", []),
            scope=d.get("scope", []),
        ))
    return out


def _read_trace_metrics(trace_id: str) -> tuple[float | None, list[dict], dict]:
    """只读 trace：拿 embed 的 cos、gold 事件的完整名次、以及【选择步】的结果。

    第三个返回值是 `select` 事件（§2.1c）。它记着块编号 / why / 越界编号 / 原始输出，
    所以新判据（挑没挑中）也能走这条与生产同构的路径，不用另起一套。
    """
    cos = None
    details: list[dict] = []
    sel: dict = {}
    for e in read_trace(trace_id):
        if e["stage"] == "embed":
            cos = e.get("cos_to_gold")
        elif e["stage"] == "gold":
            details = e.get("details", [])
        elif e["stage"] == "select":
            sel = e
    return cos, details, sel


def run_eval(box, embedder, items: list[GoldItem], k: int = 8,
             generator=None, use_bm25: bool = True,
             budget_chars: int = 8000,
             strip_scope: bool | None = None,
             tie_gap: float | None | object = _PROD_DEFAULT,
             corpus: tuple[str, ...] | None = None) -> list[Row]:
    """跑一遍评测集。

    `strip_scope=None` ⇒ 取**生产默认**（`scope.SCOPE_STRIP_DEFAULT`）。
    ⚠️ 但**要写进结论的脚本请显式传值** —— 不然"eval 脚本吃默认值"的漂移口又开一次
    （§7 J 已经栽过：脚本吃旧预算，报告与生产对不上）。

    🆕 **`tie_gap`：默认 = 「取生产默认」**（2026-10-14 修，用户裁决「评测对齐生产」）。
    🔴 **修之前这里是 `None`，而 `None` 在这个参数上是【合法真值 = 关】**
    —— 与 `strip_scope` 的 `None`（= 取默认）**语义相反**，可两个参数位置长得一样
    ⇒ 谁都不传时：`strip_scope` 对、`tie_gap` 错。正是 `§8Z9.3` 记的那个「两入口不等」。
    ⇒ 现在两个参数的 `None`-语义**统一**了，但 `tie_gap` **不能用 `None` 表示"取默认"**
    （那是"关"），所以用一个**哨兵** `_PROD_DEFAULT`。
    ⚠️ **要吃旧行为（平分裁决关）的脚本，必须显式写 `tie_gap=None`**（§7 J 的同一条）；
    本仓库 4 个历史脚本已按此**逐条钉住**（`cos_separation` / `gen_layer_check` /
    `prod_select` / `select_layer_check`）。判据：`eval/readings-line-prereg-2026-10-14.md`。
    """
    if strip_scope is None:
        from .scope import SCOPE_STRIP_DEFAULT
        strip_scope = SCOPE_STRIP_DEFAULT
    if tie_gap is _PROD_DEFAULT:          # 哨兵 ⇒ 取生产默认（**不许**直接用 None 代替）
        from .pipeline import TIE_GAP_DEFAULT
        tie_gap = TIE_GAP_DEFAULT
    rows: list[Row] = []
    for it in items:
        # 🆕 P1 预注册 §5.2：gold 所在索引没被加载 ⇒ 结构性无解。
        # 不跑模型、不计分，只单列计数。**绝不许算成答错**。
        if corpus is not None and it.scope and not set(it.scope) <= set(corpus):
            rows.append(Row(
                id=it.id, question=it.question, cos=None,
                k_min_to_enter=None, fused_rank=None, k_min_vector=None,
                k_min_bm25=None, in_context=False, dropped_by_budget=False,
                n_gold=len(it.gold), trace_id="", expect=it.expect,
                provenance=it.provenance, not_covered=True,
            ))
            continue
        # 把 gold 与 primary 并起来一起交给 pipeline —— 一次检索算出全部名次
        want = sorted(set(it.gold) | set(it.primary))
        r = box.ask(it.question, embedder, generator, k=k, use_bm25=use_bm25,
                    budget_chars=budget_chars, strip_scope=strip_scope,
                    tie_gap=tie_gap,
                    gold_chunk_ids=want or None)
        # 🆕 v1.1：被停的那题单列，**不进任何分母**；继续跑下去只会产出一串
        #    半截 trace，把「没跑到」污染成「答错」。直接停整轮。
        if getattr(r, "status", "completed") == "stopped":
            rows.append(Row(
                id=it.id, question=it.question, cos=None,
                k_min_to_enter=None, fused_rank=None, k_min_vector=None,
                k_min_bm25=None, in_context=False, dropped_by_budget=False,
                n_gold=len(it.gold), trace_id=r.trace_id, expect=it.expect,
                provenance=it.provenance, stopped=True,
            ))
            break
        cos, details, sel = _read_trace_metrics(r.trace_id)
        by_id = {d["chunk_id"]: d for d in details if "error" not in d}
        ok = [by_id[c] for c in it.gold if c in by_id]
        pok = [by_id[c] for c in it.primary if c in by_id]
        rows.append(Row(
            id=it.id, question=it.question, cos=cos,
            k_min_to_enter=min((d["k_min_to_enter"] for d in ok), default=None),
            fused_rank=min((d["rank_fused_at_k"] for d in ok if d["rank_fused_at_k"]),
                           default=None),
            k_min_vector=min((d["rank_vector_full"] for d in ok), default=None),
            k_min_bm25=min((d["rank_bm25_full"] for d in ok
                            if d["rank_bm25_full"] is not None), default=None),
            in_context=any(d["in_context"] for d in ok),
            dropped_by_budget=any(d["dropped_by_budget"] for d in ok),
            k_min_primary=(min((d["k_min_to_enter"] for d in pok), default=None)
                           if pok else None),
            primary_in_context=any(d["in_context"] for d in pok),
            n_gold=len(it.gold), trace_id=r.trace_id, expect=it.expect,
            top_sim=r.top_sim, answer=r.answer, provenance=it.provenance,
            picked=r.picked, why=r.why, abstain_reason=r.abstain_reason,
            out_of_range=sel.get("out_of_range", []), sel_parsed=sel.get("parsed"),
        ))
    return rows


def doc_coverage(items: list[GoldItem], chunks: list[dict]) -> dict:
    """题集盖住了语料的哪些部分 —— 用来决定下一批题该往哪儿出。

    只看 gold 落在哪个文档，不看问题文本。目的是暴露"某整块语料一道题都没有"
    这种偏置：如果 12 道题全落在 3 个文档上，评测结论就只代表那 3 个文档。
    """
    from collections import defaultdict
    docs_root: dict[str, set[str]] = defaultdict(set)
    for c in chunks:
        doc = c["doc"]
        docs_root[doc.split("/", 1)[0]].add(doc)

    hit_root: dict[str, set[str]] = defaultdict(set)
    for it in items:
        for g in it.gold:
            doc = g.split("::", 1)[0]
            hit_root[doc.split("/", 1)[0]].add(doc)

    out = []
    for root in sorted(docs_root):
        tot = len(docs_root[root])
        hit = len(hit_root.get(root, ()))
        out.append({"root": root, "n_docs": tot, "n_covered": hit})
    return {"roots": out,
            "n_docs": sum(len(v) for v in docs_root.values()),
            "n_covered": sum(len(v) for v in hit_root.values())}


def _pct(xs: list[int], q: float) -> int | None:
    if not xs:
        return None
    s = sorted(xs)
    i = min(len(s) - 1, int(round(q * (len(s) - 1))))
    return s[i]


def summarize(rows: list[Row], k: int) -> dict:
    # 结构性无解的题**不进任何分母**（P1 §5.2）；单列计数给读的人看。
    uncovered = sum(1 for r in rows if r.not_covered)
    # 🆕 v1.1：被急停打断的题同样**不进分母**，单列计数。
    stopped = sum(1 for r in rows if r.stopped)
    ans = [r for r in rows if r.expect != "abstain" and not r.not_covered and not r.stopped]
    n = len(ans)
    if not n:
        return {"not_covered": uncovered, "stopped": stopped}
    ks = [r.k_min_to_enter for r in ans if r.k_min_to_enter is not None]
    demoted = [r for r in ans if r.fusion_delta is not None and r.fusion_delta > 0]
    helped = [r for r in ans if r.fusion_delta is not None and r.fusion_delta < 0]
    return {
        "n": n,
        "in_pool": sum(1 for r in ans if r.k_min_to_enter is not None and r.k_min_to_enter <= k),
        "in_context": sum(1 for r in ans if r.in_context),
        "dropped_by_budget": sum(1 for r in ans if r.dropped_by_budget),
        # 同一个词盖了两件事，拆开：
        #   整题掉出   = 该题没有任何 gold 块进 prompt（被预算挤的只是其中一部分原因）
        #   只是掉了一块 = 另有 gold 块进了 prompt ⇒ 这题在装配层其实没死
        "dropped_whole": sum(1 for r in ans if r.dropped_by_budget and not r.in_context),
        "dropped_partial": sum(1 for r in ans if r.dropped_by_budget and r.in_context),
        "fusion_demoted": len(demoted),
        "fusion_helped": len(helped),
        "fusion_neutral": len([r for r in ans if r.fusion_delta == 0]),
        "k_p50": _pct(ks, 0.5), "k_p80": _pct(ks, 0.8), "k_max": max(ks) if ks else None,
        "not_covered": uncovered,
        "stopped": stopped,
    }


# ── 生效配置自证（§8Q.5 方案 C）────────────────────────────────────────────────
# 🚩 为什么要有这一段：报告头原先只写「预算见 trace」—— 把口径**推给了一份人不会去读的文件**。
#    而配置**本来就已经在 trace 里**（§9 红线：配置必须进 trace）⇒ 这里只是把它**抬到报告上**。
#    ⇒ 「这份报告是哪个口径跑的」从此写在报告自己身上，不靠人记、不靠事后考古。
CONFIG_KEYS = ("k", "budget_chars", "min_sim", "strip_scope", "tie_gap")
_UNRECORDED = "<未记录>"          # 老 trace 里没有这个字段 —— 如实写，**不许替它编一个值**


def _first_run(rows) -> dict | None:
    """取这批 rows 里**第一条能读到的** trace 的 `run` 事件。取不到返回 `None`。

    `effective_config` 与 `effective_index_fp` 都走它 —— **只读一处**，
    免得「配置从 trace 自取、语料指纹却从别处猜」这种分叉。
    """
    for r in rows:
        tid = getattr(r, "trace_id", None)
        if not tid:
            continue
        try:
            events = read_trace(tid)
        except Exception:
            continue
        run = next((e for e in events if e.get("stage") == "run"), None)
        if run is not None:
            return run
    return None


def effective_config(rows) -> dict | None:
    """从**这批 rows 的 trace** 里取出生效配置。取不到就返回 `None`（调用方要如实说「不可自证」）。"""
    run = _first_run(rows)
    if run is None:
        return None
    return {k: run.get(k, _UNRECORDED) for k in CONFIG_KEYS}


def effective_index_fp(rows) -> str | None:
    """**语料指纹**（trace `run` 事件的 `index_fp`）—— 报告名要连它一起锁（`ADR-0014 §8.1`）。

    ⚠️ 老 trace 可能没有这个字段 ⇒ **返回 `None`，由落名处写成 `nocorpus`**，
    **不许替它编一个值**（与 `_UNRECORDED` 同一条纪律）。
    """
    run = _first_run(rows)
    if run is None:
        return None
    fp = run.get("index_fp")
    return fp if isinstance(fp, str) and fp else None


def config_fp(cfg: dict | None) -> str | None:
    """配置指纹：**同一个口径 → 同一个指纹**（所以同名可覆盖），**口径一变 → 换名**。"""
    if not cfg:
        return None
    blob = json.dumps(cfg, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:8]


def report_filename(safe: str, cfg_fp: str | None = None, *,
                    corpus_fp: str | None = None,
                    gen_spec: str | None = None) -> str:
    """报告的落盘名 —— **三种变化都不许覆盖同名**（`§8Q.5` 方案 C ＋ 2026-10-14 扩）。

    2026-10-14 之前只锁**配置**一样 ⇒ 两种换法仍会**覆盖同名**：
    ① 换语料（`ADR-0014 §8.1`）· ② 同一个 `embed`+口径下换生成器
    （`--gen qwen:qwen-plus` 与不带 `--gen` 会撞）。用户 2026-10-14 裁「修」。
    ⇒ 名字现在锁**三样**：**语料** · **生成器** · **生效配置**。

    🚩 两样指纹都取自 **trace 自取**（`run` 事件的 `index_fp` / 五个配置键），**不是人写的标注**。
    任何一样取不到都退化成 `nocorpus` / `nogen` / `nocfg`
    —— **它们不会覆盖到任何生产报告名上**（照 `nocfg` 的老先例）。

    ⚠️ **语料段插在 embedder 之后**是有意的：两个消费方用的是**前缀**匹配
    （`eval/gen_layer_check.py` 的 `glob(f"{REPORT.stem}*.md")` ·
    `eval/report_meta_selftest.py` 的 `startswith("report-qwen_text-embedding-v4-")`）⇒ 插在这里它们不用改。
    """
    g = (gen_spec or "").replace(":", "_").replace("/", "_")
    return (f"report-{safe}-{corpus_fp or 'nocorpus'}-{g or 'nogen'}-{cfg_fp or 'nocfg'}.md")


def config_line(rows) -> str:
    """报告头那一行。取不到配置时**必须明说不可自证**，不许静默留白。"""
    cfg = effective_config(rows)
    if cfg is None:
        return ("- ⚠️ **生效配置：取不到**（这批 rows 没有可用 trace）⇒ **本报告的口径不可自证** ——"
                "别拿它当『现状』引用。")
    parts = " · ".join(f"`{key}={cfg[key]}`" for key in CONFIG_KEYS)
    return f"- **生效配置（从 trace `run` 事件自取）**：{parts} · 配置指纹 `{config_fp(cfg)}`"


def render_markdown(rows: list[Row], k: int, embed_spec: str, gen_spec: str | None,
                    coverage: dict | None = None) -> str:
    ans = [r for r in rows if r.expect != "abstain" and not r.not_covered]
    abst = [r for r in rows if r.expect == "abstain"]
    uncov = [r for r in rows if r.not_covered]
    s = summarize(rows, k)
    cos_vals = [r.cos for r in ans if r.cos is not None]
    cos_median = statistics.median(cos_vals) if cos_vals else None
    n = len(ans)
    prim = [r for r in ans if r.k_min_primary is not None]
    prim_n = len(prim)
    prim_ctx = sum(1 for r in prim if r.primary_in_context)

    L = [
        "# RAGBox 评测报告",
        "",
        f"- embedder: `{embed_spec}`",
        f"- generator: `{gen_spec or '（未启用）'}`",
        f"- 基准配置：k = {k}，双路 RRF（**下面是实际生效值** —— 两者不一致就是 bug）",
        config_line(rows),
        f"- 可答题 {n} 道，应弃答题 {len(abst)} 道",
        "",
    ]
    if uncov:
        L.append(f"- ⚠️ **结构性无解 {len(uncov)} 道**（gold 所在索引未加载，"
                 f"**不计入任何分母**）：{'、'.join(r.id for r in uncov)}")
        L.append("")

    assisted = [r for r in ans if r.provenance == "retriever-assisted"]
    if assisted:
        L += [
            f"> ⚠️ **{len(assisted)} 道题的 gold 是从检索器候选里挑的**"
            f"（{'、'.join(r.id for r in assisted)}）。",
            "> 这类题目的 recall 是**按定义就成立**的（gold 本来就出自那些候选），",
            "> 不能拿来评价检索能力。要让它们有意义，得改从原文里字面定位 gold。",
            "",
        ]

    L += [
        "## 一、按环节分堆（哪一步在丢东西）",
        "",
        f"| 环节 | 结论 |",
        f"|---|---|",
        f"| **检索** | {s.get('in_pool')}/{n} 题 gold 进了 top-{k} 候选池 |",
        f"| **融合** | 拖后腿 {s.get('fusion_demoted')} 题　帮忙 {s.get('fusion_helped')} 题　无影响 {s.get('fusion_neutral')} 题 |",
        f"| **装配** | {s.get('in_context')}/{n} 题 gold 真的进了 prompt；"
        f"整题掉出 {n - (s.get('in_context') or 0)} 题（其中因预算被挤 {s.get('dropped_whole')} 题）；"
        f"另有 {s.get('dropped_partial')} 题只是**部分** gold 块被挤（仍有块进了，不算死在装配层）|",
        f"| **权威出处** | {prim_ctx}/{prim_n} 题（设了 primary 的）把**权威块**送进了 prompt |",
        f"| **生成** | ⬜ 需人工列（见下表最后一列） |",
        "",
        "## 二、k 需求分布（要救回全部，k 得开到多大）",
        "",
        f"- 中位 **k≥{s.get('k_p50')}**　80 分位 **k≥{s.get('k_p80')}**　最大 **k≥{s.get('k_max')}**",
        "",
        "> 这一行就是「调 k 到底有没有用」的答案。若 80 分位远大于当前 k，",
        "> 说明多数题只是被排低了（调 k 可救）；若最大 k 很大而中位很小，",
        "> 说明是少数几题在拖后腿，得单独看它们是切块问题还是嵌入问题。",
        "",
        "## 三、逐题",
        "",
        "| id | 问题 | cos | 池内需k | vec | bm25 | 融合# | 融合Δ | 权威# | 进上下文 | 自动判读 | 答案对不对 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|:--:|---|---|",
    ]
    for r in ans:
        q = r.question if len(r.question) <= 30 else r.question[:29] + "…"
        d = r.fusion_delta
        L.append(
            f"| {r.id} | {q} | {'' if r.cos is None else f'{r.cos:.3f}'} | "
            f"{r.k_min_to_enter if r.k_min_to_enter is not None else '-'} | "
            f"{r.k_min_vector or '-'} | {r.k_min_bm25 or '-'} | "
            f"{r.fused_rank or '-'} | "
            f"{'' if d is None else ('+' if d > 0 else '') + str(d)} | "
            f"{(r.k_min_primary if r.k_min_primary is not None else '—')} | "
            f"{'✓' if r.in_context else '✗'} | {r.label(k, cos_median)} | {r.verdict or ' '} |"
        )

    if prim and prim_ctx < prim_n:
        miss = [r for r in prim if not r.primary_in_context]
        L += ["", "### ⚠️ 找到了「讲这件事的文档」，没找到「就是这件事的文档」", "",
              "| id | 权威块进池需 k | 权威块名次 | 但 gold 里别的块进了 |",
              "|---|---:|---:|---|"]
        for r in miss:
            L.append(f"| {r.id} | {r.k_min_primary} | {r.fused_rank or '未进池'} | ✓ |")
        L += ["", "> 这类失败**旧口径看不见**（gold 平铺列表 → 命中任一就算过）。",
              "> 而契约/规范原文用的是字段名、类型、约束，**它不谈论自己是什么**；",
              "> 复盘/教程会大量出现主题词 ⇒ 向量与 BM25 都把二手转述排在前面。"]

    if abst:
        L += ["", "## 四、应弃答题（语料外）", "",
              "| id | 问题 | top_sim |", "|---|---|---:|"]
        for r in abst:
            L.append(f"| {r.id} | {r.question} | {r.top_sim} |")

    if coverage:
        L += ["", "## 五、题集覆盖度（下一批题该往哪儿出）", "",
              "| 语料根 | 文档数 | 已有题的文档 |", "|---|---:|---:|"]
        for r in coverage["roots"]:
            flag = " ⚠️ 空白" if r["n_covered"] == 0 else ""
            L.append(f"| {r['root']} | {r['n_docs']} | {r['n_covered']}{flag} |")
        L.append(f"| **合计** | **{coverage['n_docs']}** | **{coverage['n_covered']}** |")
        blank = [r["root"] for r in coverage["roots"] if r["n_covered"] == 0]
        if blank:
            L += ["", f"> ⚠️ 完全没出过题的：{'、'.join(blank)}。"
                      "若这些语料在你真实使用里也常被查，就该补题。"]

    real = [r for r in ans if r.provenance == "literal"]
    if real and len(real) < len(ans):
        L += ["", "### 按出题来源分组（起草题只够验证管道，不足以支撑结论）", "",
              "| 来源 | 题数 | 进池 |", "|---|---:|---:|",
              f"| 真实/字面定位（`literal`） | {len(real)} | "
              f"{sum(1 for r in real if r.k_min_to_enter and r.k_min_to_enter <= k)} |",
              f"| 起草题（其余） | {len(ans) - len(real)} | "
              f"{sum(1 for r in ans if r.provenance != 'literal' and r.k_min_to_enter and r.k_min_to_enter <= k)} |"]

    L += [
        "",
        "---",
        "",
        "## 怎么读",
        "",
        "- **池内需k**：让 gold 进候选池所需的**最小 k**（= 两路完整名次取小）。",
        "  比当前 k 大 ⇒ 这个 k 下它根本不在池里，**融合和装配都无从谈起**。",
        "- **vec / bm25**：完整名次（不截断）。两路都大 ⇒ 切块或嵌入的问题；",
        "  一路小一路大 ⇒ 那一路是救命的那条。",
        "- **融合Δ** = 融合名次 − 池内需k。**正数 = 融合把它排得比单路最好还靠后**。",
        "  这是「融合到底帮了还是害了」的直接度量。",
        "- **进上下文**：gold 有没有真的进 prompt。这是最后一个不可逆的关口——",
        "  它 ✗ 而前面全 ✓，就是「看起来完全正常」的那种失败。",
        "- **答案对不对**：留空给你填。`进上下文 ✓` + `答案 ✗` ⇒ **生成阶段**的问题。",
        "- **cos 中位**用于把「未进池」再分一层：低于中位疑嵌入/措辞，高于中位疑排序。",
        "  这是**提示**不是判决——它依赖的切分点是本批题的中位，题量大了要重算。",
        "",
    ]
    return "\n".join(L)


def write_report(rows: list[Row], k: int, embed_spec: str, gen_spec: str | None,
                 path: Path | None = None, coverage: dict | None = None) -> Path:
    # 按 embedder 分文件——对照实验要求两份报告能并排看，而不是互相覆盖
    # 🆕 再按【生效配置指纹】分一次（§8Q.5 方案 C）：口径变了就换名，
    #    于是「同一个文件名、不同数字、无痕迹」这件事在文件系统层面被挡住。
    # 🆕 2026-10-14 再补上【语料指纹】与【生成器】（`ADR-0014 §8.1`）：换语料、
    #    或同一个 embed+口径下换 `--gen`，此前都会**覆盖同名**。
    safe = embed_spec.replace(":", "_").replace("/", "_")
    p = path or REPORT.with_name(report_filename(
        safe, config_fp(effective_config(rows)),
        corpus_fp=effective_index_fp(rows), gen_spec=gen_spec))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_markdown(rows, k, embed_spec, gen_spec, coverage), encoding="utf-8")
    return p

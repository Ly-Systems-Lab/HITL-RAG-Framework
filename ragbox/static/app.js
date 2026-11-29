/* RAGBox UI —— 原生 JS，无构建、无 CDN。
 * 🔴 所有 trace 来源的文字一律用 textContent 渲染，**绝不 innerHTML**（语料是原文）。
 */
'use strict';

const TOKEN = document.querySelector('meta[name="ragbox-token"]').content;

let currentJobId = null;
let currentTraceId = null;
let pollTimer = null;

// ---------------------------------------------------------------- 基础设施

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined && text !== null) n.textContent = String(text);
  return n;
}

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || ('HTTP ' + r.status));
  return data;
}

function post(path, body = {}) {
  return api(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-RAGBox-Token': TOKEN },
    body: JSON.stringify(body),
  });
}

function setState(state, text) {
  const pill = document.getElementById('statePill');
  pill.className = 'pill ' + (state || 'idle');
  pill.textContent = text;
  document.getElementById('stopBtn').disabled = (state !== 'running');
}

function fmtNum(n) {
  if (n === null || n === undefined) return '∞';
  return n >= 1000 ? Math.round(n / 1000) + 'k' : String(n);
}

// 当前配置：值来自服务端**启动参数**，不是写死的字符串。
async function loadConfig() {
  const box = document.getElementById('cfgLine');
  let c;
  try { c = await api('/api/config'); }
  catch (e) { box.textContent = '当前配置读取失败'; return; }
  const bits = [
    '嵌入 ' + c.embed,
    c.gen ? '选择 ' + c.gen : '选择 关（只检索）',
    c.judge ? '判读 开（' + c.judge_gen + '）' : '判读 关',
    '预算 ' + fmtNum(c.max_steps) + ' 步 / ' + fmtNum(c.max_tokens) +
      ' token / ' + (c.max_seconds === null ? '∞' : c.max_seconds + 's'),
  ];
  box.textContent = '当前配置 · ' + bits.join(' · ');
}

// ---------------------------------------------------------------- 列表

async function loadTraces() {
  let data;
  try { data = await api('/api/traces?limit=50'); }
  catch (e) { return; }
  const box = document.getElementById('traceList');
  box.textContent = '';
  for (const t of (data.traces || [])) {
    const item = el('div', 'item');
    if (t.trace_id === currentTraceId) item.classList.add('active');
    item.appendChild(el('span', 'q', t.query || '（无问题记录）'));
    const meta = el('span', 'meta', t.trace_id + ' · ' + t.n_events + ' 事件');
    if (t.status === 'stopped') meta.appendChild(el('span', 'stop-tag', ' · ⛔ 已停止'));
    if (t.judged) meta.appendChild(el('span', 'ok-tag', ' · 已判读'));
    item.appendChild(meta);
    item.onclick = () => openTrace(t.trace_id);
    box.appendChild(item);
  }
  if (!box.childElementCount) box.appendChild(el('p', 'hint', '还没有 trace'));
}

async function openTrace(tid) {
  currentTraceId = tid;
  let d;
  try { d = await api('/api/traces/' + encodeURIComponent(tid)); }
  catch (e) { alert(e.message); return; }
  renderTrace(d);
  loadTraces();
}

// ---------------------------------------------------------------- 渲染

function renderTrace(d) {
  const view = document.getElementById('view');
  view.textContent = '';
  const rep = d.report;
  if (!rep) {
    view.appendChild(el('p', 'err', d.error || '读不到体检单'));
    return;
  }

  const head = el('div', 'trace-head');
  head.appendChild(el('div', 'q', rep.query || '（无问题记录）'));
  head.appendChild(el('div', 'meta',
    rep.trace_id + ' · ' + (rep.time || '') + ' · ' + d.event_count + ' 事件'));
  // 这条 trace **实跑**用的模型 —— 从 trace 字段读，不是从当前配置猜
  const cfg = rep.config || {};
  const judge = rep.judge || {};
  const tc = [
    '嵌入 ' + (cfg.embed_spec || '—'),
    '选择 ' + (cfg.gen_spec || '关（只检索）'),
    judge.present ? ('判读 ' + (judge.spec || '开'))
      : (judge.skipped ? '判读 未跑' : '判读 无记录'),
  ];
  head.appendChild(el('div', 'meta', '实跑：' + tc.join(' · ')));
  view.appendChild(head);

  if (rep.status === 'stopped') {
    const st = rep.stop || {};
    view.appendChild(el('div', 'banner stop',
      '⛔ 已停止（' + (st.reason || '?') + '）· 最后阶段 ' + (st.last_stage || '—') +
      ' · 步数 ' + (st.steps != null ? st.steps : '—') +
      ' · token≈' + (st.tokens_est != null ? st.tokens_est : '—') +
      ' —— 这不是一次完整查询'));
  }

  // 漏斗
  const f = rep.funnel || {};
  const stats = el('div', 'funnel');
  const addStat = (k, v) => {
    const s = el('div', 'stat');
    s.appendChild(el('div', 'k', k));
    s.appendChild(el('div', 'v', v));
    stats.appendChild(s);
  };
  addStat('全库块数', f.n_chunks != null ? f.n_chunks : '—');
  addStat('融合并集', f.union != null ? f.union : '—');
  addStat('进池块数', f.n_kept != null ? f.n_kept : '—');
  addStat('预算挤掉', f.n_dropped != null ? f.n_dropped : '—');
  const picked = f.picked || [];
  addStat('挑中', picked.length ? picked.join(', ')
    : (f.sel_state === 'skipped' ? '未做（无选择器）' : '0'));
  view.appendChild(stats);

  // 答案
  const ans = el('div', 'answer' + (rep.answer ? '' : ' empty'),
    rep.answer || '（没有答案正文：本次只检索，或弃答）');
  const secA = el('div', 'section');
  secA.appendChild(el('h3', null, '答案（语料原文逐字）'));
  secA.appendChild(ans);
  view.appendChild(secA);

  // 候选池：默认折叠，点开看**全文**（trace 里没有正文 ⇒ 现读自索引）
  const blocks = rep.blocks || [];
  if (blocks.length) {
    const secB = el('div', 'section');
    secB.appendChild(el('h3', null,
      '候选池 ' + blocks.length + ' 块（点任一块看全文）'));
    if (rep.block_text_source === 'missing') {
      secB.appendChild(el('div', 'hint',
        '⚠️ 索引里查不到这些块的正文（可能已重建）——块号与读数仍来自 trace。'));
    } else if (rep.block_text_source === 'index') {
      secB.appendChild(el('div', 'hint',
        '正文现读自索引（不是 trace 冻结的原文）；chunk_id 不是内容哈希，' +
        '索引重建后可能与此处读数所指的版本有出入。'));
    }
    for (const b of blocks) {
      const bx = el('details', 'block');
      const h = el('summary', 'head');
      h.appendChild(el('span', 'rank', '[' + b.rank + ']'));
      h.appendChild(el('span', 'doc', b.doc || ''));
      h.appendChild(el('span', 'path', b.heading_path || ''));
      bx.appendChild(h);
      const bits = [];
      if (b.cos != null) bits.push('cos ' + b.cos);
      if (b.pool_rank != null) bits.push('池名次 ' + b.pool_rank + '/' + b.pool_n);
      if (b.dual) bits.push('双路');
      bits.push(b.chunk_id);
      bx.appendChild(el('div', 'scores', bits.join(' · ')));
      if (b.text) {
        bx.appendChild(el('pre', 'block-text', b.text));
      } else {
        bx.appendChild(el('div', 'hint', '（索引里没有这块的正文）'));
      }
      secB.appendChild(bx);
    }
    view.appendChild(secB);
  }

  // 判读（可能是运行内联的，也可能是事后补的 —— 后者来自旁路文件）
  if (judge.present) {
    const secJ = el('div', 'section');
    secJ.appendChild(el('h3', null, '判读（模型排序意见 · 未经校验 · 不改挑选）'));
    secJ.appendChild(el('div', 'banner',
      '判读模型：' + (judge.spec || '（未记录）') +
      (judge.same_model
        ? ' ⚠️ 与挑选同一个模型 ⇒ 这一致不算独立证据'
        : ' · 与挑选不同的模型') +
      (judge.posthoc
        ? ' · 后置判读' + (judge.judged_at ? '（' + judge.judged_at + '）' : '')
        : '')));
    if ((judge.rank || []).length) {
      // 把块号翻译成文档名 —— 只给数字，读者还得回头翻候选池
      const byRank = {};
      for (const b of blocks) byRank[b.rank] = b;
      const fmtRank = (x) => (byRank[x]
        ? x + '（' + (byRank[x].doc || '') + '）' : String(x));
      secJ.appendChild(el('div', null,
        '排序（模型意见，非结论）：' + judge.rank.map(fmtRank).join(' → ')));
    } else {
      secJ.appendChild(el('div', 'err',
        judge.parsed === false
          ? '模型输出里没有 RANK 行 ⇒ 没有可信排序'
          : '没有排序结果'));
    }
    if (judge.why) {
      secJ.appendChild(el('div', 'hint', '理由（模型的话，非答案）：' + judge.why));
    }
    if ((judge.out_of_range || []).length) {
      secJ.appendChild(el('div', 'err',
        '模型报了不存在的块号：' + judge.out_of_range.join('、') + '（没有静默丢掉）'));
    }
    view.appendChild(secJ);
  } else if (judge.skipped) {
    const secJ = el('div', 'section');
    secJ.appendChild(el('h3', null, '判读'));
    secJ.appendChild(el('div', 'banner', '未跑：' + (judge.reason || '—')));
    view.appendChild(secJ);
  }

  // 下一步
  const acts = d.next_actions || [];
  if (acts.length) {
    const secC = el('div', 'section');
    secC.appendChild(el('h3', null, '下一步'));
    const wrap = el('div', 'actions');
    for (const a of acts) {
      const btn = el('button', 'action');
      btn.type = 'button';
      btn.appendChild(document.createTextNode(a.label));
      btn.appendChild(el('span', 'why', a.why || ''));
      btn.onclick = () => runAction(rep.trace_id, a.id);
      wrap.appendChild(btn);
    }
    secC.appendChild(wrap);
    view.appendChild(secC);
  }

  // 为什么某些按钮没出现 —— 只说机械可判的原因，不猜
  const why = hiddenReasons(rep, acts);
  if (why.length) {
    const secD = el('div', 'section');
    secD.appendChild(el('h3', null, '为什么没有更多按钮'));
    const ul = el('ul', 'why-list');
    for (const t of why) ul.appendChild(el('li', null, t));
    secD.appendChild(ul);
    view.appendChild(secD);
  }
}

function hiddenReasons(rep, acts) {
  // 被停的那次只解释「为什么停了」，不解释「为什么没有别的按钮」
  if ((rep.status || 'completed') !== 'completed') return [];
  const has = {};
  for (const a of (acts || [])) has[a.id] = true;
  const f = rep.funnel || {};
  const cfg = rep.config || {};
  const judge = rep.judge || {};
  const out = [];
  if (!has.add_selector && cfg.gen_spec) {
    out.push('已带选择器（' + cfg.gen_spec + '）⇒ 不提示「深度排查」');
  }
  if (!has.increase_budget && !(f.n_dropped > 0)) out.push('没有块被预算挤掉');
  if (!has.increase_k && (f.picked || []).length) out.push('已经挑中块');
  if (!has.run_judge && judge.present) out.push('已经跑过判读');
  if (!has.disable_scope_strip && !f.scope_triggered) out.push('没有触发范围词剥离');
  return out;
}

// ---------------------------------------------------------------- 任务

function startPolling() {
  setState('running', '运行中');
  document.getElementById('askBtn').disabled = true;
  const prog = document.getElementById('progress');
  prog.hidden = false;
  prog.textContent = '';
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(pollJob, 700);
  pollJob();
}

function renderProgress(j) {
  const box = document.getElementById('progress');
  box.hidden = false;
  box.textContent = '';
  box.appendChild(el('div', null,
    '任务 ' + j.job_id + ' · ' + j.state +
    (j.exit_code != null ? ' · rc=' + j.exit_code : '')));
  const stages = (j.progress || []).map(p =>
    p.stage + (p.retriever ? '(' + p.retriever + ')' : ''));
  if (stages.length) box.appendChild(el('div', 'mono', stages.join(' → ')));
  if (j.kind === 'judge') {
    const r = j.result || {};
    if (r.judge) {
      const v = r.judge;
      box.appendChild(el('div', null,
        '判读完成 · ' + (v.spec || '') +
        (r.judge_path ? ' · 已记入旁路文件' : ' · 未落盘（--no-write）') +
        ((v.rank || []).length
          ? ' · 排序 ' + v.rank.join(' → ')
          : ' · 模型没给 RANK 行')));
    } else if (r.error) {
      box.appendChild(el('div', 'err', '判读失败：' + r.error));
    } else if ((j.stdout_extra || []).length) {
      box.appendChild(el('pre', 'mono', j.stdout_extra.join('\n')));
    }
  }
  const tail = (j.stderr_tail || []).slice(-6).join('\n');
  if (tail) {
    const pre = el('pre', 'mono', tail);
    pre.style.whiteSpace = 'pre-wrap';
    box.appendChild(pre);
  }
  if (j.note) box.appendChild(el('div', 'err', j.note));
  if (j.state === 'failed') {
    const errLine = (j.stderr_tail || []).filter(x => x && x.trim()).slice(-1)[0] || '';
    box.appendChild(el('div', 'err',
      '任务失败（rc=' + (j.exit_code != null ? j.exit_code : '—') + '）' +
      (errLine ? '：' + errLine.slice(0, 300) : '——子进程没有留下错误行')));
  }
}

async function pollJob() {
  if (!currentJobId) return;
  let j;
  try { j = await api('/api/jobs/' + encodeURIComponent(currentJobId)); }
  catch (e) { return; }
  renderProgress(j);

  if (['completed', 'stopped', 'failed', 'killed'].indexOf(j.state) < 0) return;
  if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  document.getElementById('askBtn').disabled = false;
  const map = { completed: ['done', '完成'], stopped: ['stopped', '已停止'], failed: ['failed', '失败'] };
  const s = map[j.state] || ['idle', j.state];
  setState(s[0], s[1]);

  // failed 时目标 trace **不会被创建**；不要再 openTrace（那会弹「没有这条 trace」，
  // 把真正的子进程错误盖掉）。错误已经由 renderProgress 打在进度区。
  if (j.state === 'failed') {
    loadTraces();
    return;
  }
  if (j.kind === 'judge') {
    if (j.trace_id && j.trace_exists !== false) await openTrace(j.trace_id);
  } else if (j.trace_id && j.trace_exists !== false) {
    currentTraceId = j.trace_id;
    await openTrace(j.trace_id);
  }
  loadTraces();
}

async function runAction(tid, actionId) {
  try {
    const r = await post('/api/traces/' + encodeURIComponent(tid) +
                         '/actions/' + encodeURIComponent(actionId));
    if (r.job_id) {
      currentJobId = r.job_id;
      if (r.trace_id) currentTraceId = r.trace_id;
      startPolling();
    }
  } catch (e) { alert(e.message); }
}

// ---------------------------------------------------------------- 绑定

document.getElementById('askForm').addEventListener('submit', async (ev) => {
  ev.preventDefault();
  const q = document.getElementById('query').value.trim();
  if (!q) return;
  try {
    const r = await post('/api/ask', { query: q });
    currentJobId = r.job_id;
    currentTraceId = r.trace_id;
    startPolling();
  } catch (e) { alert(e.message); }
});

document.getElementById('stopBtn').addEventListener('click', async () => {
  if (!currentJobId) return;
  const btn = document.getElementById('stopBtn');
  btn.disabled = true;
  try {
    await post('/api/jobs/' + encodeURIComponent(currentJobId) + '/stop');
    setState('stopped', '停止中');
  } catch (e) { alert(e.message); btn.disabled = false; }
});

document.getElementById('refreshBtn').addEventListener('click', loadTraces);

// 打开页面时：如果已有任务在跑，接上它的轮询
(async () => {
  loadConfig();
  await loadTraces();
  try {
    const h = await api('/api/health');
    if (h.busy) setState('running', '有任务在跑');
  } catch (e) { /* 忽略 */ }
})();
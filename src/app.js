import { BM25, DenseIndex, hybrid, topK, sentences, bestSentenceByKeywords } from './search.js';

const $ = (s) => document.querySelector(s);
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const PALETTE = ['#7c9cff', '#f472b6', '#34d399', '#fbbf24', '#60a5fa', '#c084fc', '#fb7185', '#2dd4bf', '#a3e635', '#f97316',
  '#38bdf8', '#e879f9', '#facc15', '#4ade80', '#818cf8', '#fda4af', '#5eead4', '#fcd34d'];
const EXAMPLES = [
  'making LLMs cite their sources reliably',
  'efficient fine-tuning of large language models',
  'diffusion models for video generation',
  'graph neural networks for drug discovery',
  'uncertainty estimation in deep learning',
  'retrieval augmented generation for medical questions',
];

const S = { meta: null, dense: null, bm25: null, worker: null, ready: false, pending: new Map(), seq: 0,
  cats: new Set(), cluster: null, results: [], hover: -1, active: -1, queryPt: null,
  view: { k: 1, x: 0, y: 0 } };

/* ---------- model worker ---------- */
function startWorker() {
  try {
    S.worker = new Worker(new URL('./embedder.worker.js', import.meta.url), { type: 'module' });
  } catch {
    return setModel('keyword mode', 'warn');
  }
  S.worker.onerror = () => { if (!S.ready) setModel('keyword mode (model unavailable)', 'warn'); };
  S.worker.onmessage = ({ data }) => {
    if (data.type === 'progress') setModel(`loading model ${data.value}%`);
    else if (data.type === 'ready') { S.ready = true; setModel('semantic search ✓', 'ok'); if ($('#q').value) run(); }
    else if (data.type === 'failed') setModel('keyword mode (model unavailable)', 'warn');
    else if (data.type === 'result' || data.type === 'error') {
      const p = S.pending.get(data.id);
      S.pending.delete(data.id);
      data.type === 'result' ? p.resolve(data.vectors) : p.reject(new Error(data.message));
    }
  };
  setTimeout(() => { if (!S.ready && $('#model').textContent === 'loading model…') setModel('keyword mode (model unavailable)', 'warn'); }, 45000);
}
function setModel(text, cls = '') { const m = $('#model'); m.textContent = text; m.className = `pill ${cls}`; }
function embed(texts) {
  const id = ++S.seq;
  return new Promise((resolve, reject) => { S.pending.set(id, { resolve, reject }); S.worker.postMessage({ id, texts }); });
}

/* ---------- search ---------- */
const keep = (i) => {
  const p = S.meta.papers[i];
  return (!S.cats.size || S.cats.has(p.category)) && (S.cluster === null || p.c === S.cluster);
};

async function run(similarTo = null) {
  const q = $('#q').value.trim();
  if (!q && similarTo === null) return;
  let dense = null;
  let sparse = null;
  let mode;
  if (similarTo !== null) {
    dense = S.dense.scores(S.dense.queryFromPaper(similarTo));
    mode = 'more like this · dense similarity';
  } else {
    sparse = S.bm25.scores(q);
    if (S.ready) {
      try { dense = S.dense.scores((await embed([q]))[0]); } catch { /* fall back to BM25 */ }
    }
    mode = dense ? 'hybrid · 75% dense + 25% BM25' : 'keyword · BM25 (model loading)';
  }
  if (!dense && !sparse.some((x) => x > 0)) {
    S.results = []; S.queryPt = null; $('#mode').textContent = mode;
    $('#results').innerHTML = '<li class="empty">No keyword matches. Semantic search will find related papers once the model finishes loading.</li>';
    return draw();
  }
  const scores = hybrid(dense, sparse);
  const top = topK(scores, 12, (i) => keep(i) && i !== similarTo);
  S.results = top.map((i) => ({ i, score: scores[i], raw: dense ? dense[i] : null }));
  S.active = -1;
  const w = S.results.slice(0, 5);
  const tot0 = w.reduce((a, r) => a + r.score, 0);
  if (tot0 <= 0) w.forEach((r) => { r.score = 1; });
  const tot = tot0 > 0 ? tot0 : w.length;
  S.queryPt = w.length ? { x: w.reduce((a, r) => a + S.meta.papers[r.i].x * r.score, 0) / tot, y: w.reduce((a, r) => a + S.meta.papers[r.i].y * r.score, 0) / tot } : null;
  $('#mode').textContent = mode;
  $('#rtitle').textContent = similarTo !== null ? 'Similar papers' : 'Results';
  history.replaceState(null, '', q && similarTo === null ? `#q=${encodeURIComponent(q)}` : location.pathname);
  await renderResults(q);
  draw();
}

async function renderResults(q) {
  const list = $('#results');
  if (!S.results.length) { list.innerHTML = '<li class="empty">No papers match these filters.</li>'; return; }
  // Extractive highlight: the abstract sentence closest to the query.
  const highlights = S.results.map((r) => bestSentenceByKeywords(S.meta.papers[r.i].abstract, q || S.meta.papers[r.i].title));
  if (S.ready && q) {
    try {
      const top = S.results.slice(0, 6);
      const flat = top.flatMap((r, k) => highlights[k].sentences);
      const [qv, ...sv] = await embed([q, ...flat]);
      let o = 0;
      top.forEach((r, k) => {
        const n = highlights[k].sentences.length;
        let best = 0; let bs = -1;
        for (let j = 0; j < n; j++) { const s = sv[o + j].reduce((a, x, d) => a + x * qv[d], 0); if (s > bs) { bs = s; best = j; } }
        highlights[k].best = best; o += n;
      });
    } catch { /* keep keyword highlights */ }
  }
  list.innerHTML = S.results.map((r, k) => {
    const p = S.meta.papers[r.i];
    const h = highlights[k];
    const full = h.sentences.map((s, j) => (j === h.best ? `<mark>${esc(s)}</mark>` : esc(s))).join(' ');
    const short = `${h.best > 0 ? '… ' : ''}<mark>${esc(h.sentences[h.best])}</mark>${h.best < h.sentences.length - 1 ? ' …' : ''}`;
    const abs = `<span class="short">${short}</span><span class="full" hidden>${full}</span>`;
    const cl = S.meta.clusters[p.c];
    return `<li data-k="${k}"><div class="r-top"><span class="rank">${k + 1}</span><div>
      <a class="r-title" href="https://arxiv.org/abs/${p.id}" target="_blank" rel="noopener">${esc(p.title)}</a>
      <div class="meta"><span>${esc(p.authors.join(', '))}</span><span class="tag">${p.category}</span><span>${p.date}</span>
        <span class="tag" style="border-color:${PALETTE[p.c % PALETTE.length]}66">${esc(cl.name)}</span>
        ${r.raw !== null ? `<span>cos ${r.raw.toFixed(3)}</span>` : ''}</div>
      <div class="score"><i style="width:${Math.max(4, r.score * 100)}%"></i></div>
      <div class="abs">${abs}</div>
      <div class="actions"><button data-abs="1">Full abstract</button><button data-sim="${r.i}">↺ More like this</button><a href="https://arxiv.org/pdf/${p.id}" target="_blank" rel="noopener">PDF</a><button data-loc="${k}">◎ Show on map</button></div>
    </div></div></li>`;
  }).join('');
  list.scrollTop = 0;
}

/* ---------- map ---------- */
const cv = $('#map');
const ctx = cv.getContext('2d');
const PAD = 24;
function size() {
  const dpr = window.devicePixelRatio || 1;
  cv.width = cv.clientWidth * dpr; cv.height = cv.clientHeight * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
function toScreen(x, y) {
  const w = cv.clientWidth - 2 * PAD; const h = cv.clientHeight - 2 * PAD; const { k, x: tx, y: ty } = S.view;
  return [PAD + (x * w) * k + tx, PAD + ((1 - y) * h) * k + ty];
}
function draw() {
  const W = cv.clientWidth; const H = cv.clientHeight;
  ctx.clearRect(0, 0, W, H);
  const P = S.meta.papers;
  const hits = new Map(S.results.map((r, k) => [r.i, k]));
  const focus = S.results.length > 0;
  for (let i = 0; i < P.length; i++) {
    if (hits.has(i)) continue;
    const p = P[i];
    const [x, y] = toScreen(p.x, p.y);
    const visible = keep(i);
    ctx.globalAlpha = !visible ? 0.05 : focus ? 0.18 : 0.75;
    ctx.fillStyle = PALETTE[p.c % PALETTE.length];
    ctx.beginPath(); ctx.arc(x, y, 2.4, 0, 7); ctx.fill();
  }
  ctx.globalAlpha = 1;
  // cluster labels
  ctx.font = '600 11px Inter, system-ui, sans-serif'; ctx.textAlign = 'center';
  S.meta.clusters.forEach((c) => {
    if (S.cluster !== null && S.cluster !== c.id) return;
    const [x, y] = toScreen(c.cx, c.cy);
    const label = c.name.split(' · ').slice(0, 2).join(' · ');
    ctx.lineWidth = 4; ctx.strokeStyle = '#0a0d13'; ctx.globalAlpha = focus ? 0.5 : 0.95;
    ctx.strokeText(label, x, y); ctx.fillStyle = PALETTE[c.id % PALETTE.length]; ctx.fillText(label, x, y);
  });
  ctx.globalAlpha = 1;
  // query star + links to hits
  if (S.queryPt) {
    const [qx, qy] = toScreen(S.queryPt.x, S.queryPt.y);
    ctx.strokeStyle = '#ffffff30'; ctx.lineWidth = 1;
    S.results.slice(0, 8).forEach((r) => { const [x, y] = toScreen(P[r.i].x, P[r.i].y); ctx.beginPath(); ctx.moveTo(qx, qy); ctx.lineTo(x, y); ctx.stroke(); });
  }
  [...hits.entries()].reverse().forEach(([i, k]) => {
    const [x, y] = toScreen(P[i].x, P[i].y);
    const r = k === S.active ? 9 : 6.5 - k * 0.25;
    ctx.fillStyle = PALETTE[P[i].c % PALETTE.length]; ctx.strokeStyle = '#fff'; ctx.lineWidth = k === S.active ? 2.5 : 1.5;
    ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill(); ctx.stroke();
    if (k < 9) { ctx.fillStyle = '#0a0d13'; ctx.font = '700 9px Inter, sans-serif'; ctx.fillText(String(k + 1), x, y + 3); }
  });
  if (S.queryPt) {
    const [qx, qy] = toScreen(S.queryPt.x, S.queryPt.y);
    ctx.fillStyle = '#fff'; ctx.font = '18px sans-serif'; ctx.fillText('★', qx, qy + 6);
  }
  if (S.hover >= 0) {
    const [x, y] = toScreen(P[S.hover].x, P[S.hover].y);
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, 6, 0, 7); ctx.stroke();
  }
}
function nearest(mx, my) {
  let best = -1; let bd = 64;
  S.meta.papers.forEach((p, i) => {
    if (!keep(i)) return;
    const [x, y] = toScreen(p.x, p.y); const d = (x - mx) ** 2 + (y - my) ** 2;
    if (d < bd) { bd = d; best = i; }
  });
  return best;
}
function initMap() {
  size();
  let drag = null;
  cv.addEventListener('mousemove', (e) => {
    const r = cv.getBoundingClientRect(); const mx = e.clientX - r.left; const my = e.clientY - r.top;
    if (drag) { S.view.x = drag.x + mx - drag.mx; S.view.y = drag.y + my - drag.my; drag.moved = true; draw(); return; }
    const i = nearest(mx, my);
    if (i !== S.hover) { S.hover = i; draw(); }
    const tip = $('#tip');
    if (i < 0) { tip.style.display = 'none'; return; }
    const p = S.meta.papers[i];
    tip.innerHTML = `<b>${esc(p.title)}</b><span class="dim">${p.category} · ${esc(S.meta.clusters[p.c].name)}</span>`;
    tip.style.display = 'block';
    tip.style.left = `${Math.min(mx + 12, r.width - 290)}px`; tip.style.top = `${my + 12}px`;
  });
  cv.addEventListener('mouseleave', () => { S.hover = -1; $('#tip').style.display = 'none'; draw(); });
  cv.addEventListener('mousedown', (e) => { const r = cv.getBoundingClientRect(); drag = { mx: e.clientX - r.left, my: e.clientY - r.top, x: S.view.x, y: S.view.y, moved: false }; });
  window.addEventListener('mouseup', () => {
    if (drag && !drag.moved && S.hover >= 0) { $('#q').value = ''; run(S.hover); }
    drag = null;
  });
  cv.addEventListener('wheel', (e) => {
    e.preventDefault();
    const r = cv.getBoundingClientRect(); const mx = e.clientX - r.left; const my = e.clientY - r.top;
    const f = Math.exp(-e.deltaY * 0.0015); const k = Math.min(12, Math.max(1, S.view.k * f)); const ratio = k / S.view.k;
    S.view.x = mx - PAD - (mx - PAD - S.view.x) * ratio; S.view.y = my - PAD - (my - PAD - S.view.y) * ratio; S.view.k = k;
    draw();
  }, { passive: false });
  cv.addEventListener('dblclick', () => { S.view = { k: 1, x: 0, y: 0 }; draw(); });
  window.addEventListener('resize', () => { size(); draw(); });
}

/* ---------- boot ---------- */
async function boot() {
  const [meta, buf] = await Promise.all([
    fetch('public/data/papers.json').then((r) => r.json()),
    fetch('public/data/embeddings.bin').then((r) => r.arrayBuffer()),
  ]);
  S.meta = meta;
  S.dense = new DenseIndex(new Int8Array(buf), meta.dim);
  S.bm25 = new BM25(meta.papers.map((p) => `${p.title} ${p.title} ${p.abstract}`));
  meta.clusters.forEach((c) => {
    const pts = meta.papers.filter((p) => p.c === c.id);
    const med = (a) => a.sort((x, y) => x - y)[Math.floor(a.length / 2)];
    c.cx = med(pts.map((p) => p.x)); c.cy = med(pts.map((p) => p.y));
  });
  $('#stats').textContent = `${meta.count.toLocaleString()} papers · ${meta.clusters.length} topics · built ${meta.built}`;

  $('#examples').innerHTML = '<span class="dim">Try:</span>' + EXAMPLES.map((e) => `<span class="chip ex">${e}</span>`).join('');
  $('#examples').onclick = (e) => { if (e.target.classList.contains('ex')) { $('#q').value = e.target.textContent; run(); } };
  const MAIN = ['cs.LG', 'cs.CL', 'cs.CV', 'cs.AI', 'cs.IR', 'stat.ML'];
  meta.papers.forEach((p) => { if (!MAIN.includes(p.category)) p.category = p.category.split('.')[0] === 'cs' ? 'cs.other' : 'other'; });
  const cats = [...MAIN, 'cs.other', 'other'].filter((c) => meta.papers.some((p) => p.category === c));
  $('#cats').innerHTML = cats.map((c) => `<span class="chip cat" data-c="${c}">${c}</span>`).join('');
  $('#cats').onclick = (e) => {
    const c = e.target.dataset.c; if (!c) return;
    S.cats.has(c) ? S.cats.delete(c) : S.cats.add(c); e.target.classList.toggle('on');
    $('#q').value ? run() : draw();
  };
  $('#clusters').innerHTML = [...meta.clusters].sort((a, b) => b.size - a.size).map((c) =>
    `<span class="chip" data-cl="${c.id}"><i class="dot" style="background:${PALETTE[c.id % PALETTE.length]}"></i>${esc(c.name)} <span class="dim">${c.size}</span></span>`).join('');
  $('#clusters').onclick = (e) => {
    const chip = e.target.closest('[data-cl]'); if (!chip) return;
    const id = Number(chip.dataset.cl);
    S.cluster = S.cluster === id ? null : id;
    document.querySelectorAll('#clusters .chip').forEach((c) => c.classList.toggle('on', Number(c.dataset.cl) === S.cluster));
    $('#q').value ? run() : draw();
  };
  $('#form').onsubmit = (e) => { e.preventDefault(); run(); };
  $('#results').onclick = (e) => {
    if (e.target.dataset.abs) {
      const li = e.target.closest('li'); const f = li.querySelector('.full'); const sh = li.querySelector('.short');
      f.hidden = !f.hidden; sh.hidden = !f.hidden; e.target.textContent = f.hidden ? 'Full abstract' : 'Hide abstract';
    }
    if (e.target.dataset.sim) { $('#q').value = ''; run(Number(e.target.dataset.sim)); }
    if (e.target.dataset.loc) { S.active = Number(e.target.dataset.loc); document.querySelectorAll('#results li').forEach((li) => li.classList.toggle('active', Number(li.dataset.k) === S.active)); draw(); }
  };
  $('#results').onmouseover = (e) => {
    const li = e.target.closest('li[data-k]'); if (!li) return;
    const k = Number(li.dataset.k); if (k !== S.active) { S.active = k; draw(); }
  };

  initMap();
  draw();
  const q = new URLSearchParams(location.hash.slice(1)).get('q');
  if (q) { $('#q').value = q; run(); }
  startWorker();
}

boot();

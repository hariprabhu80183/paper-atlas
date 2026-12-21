// Retrieval core: dense (int8 cosine), sparse (BM25) and hybrid fusion.
// Pure functions with no DOM, unit-tested with `node --test`.

const STOP = new Set(
  'a an and are as at be by for from has have in into is it its of on or that the their this to was we were with which using via our can based new show'.split(' '),
);

export function tokenize(text) {
  return (text.toLowerCase().match(/[a-z][a-z0-9-]+/g) || []).filter((t) => t.length > 2 && !STOP.has(t));
}

/** Dense index over int8-quantised unit vectors (value / 127). */
export class DenseIndex {
  constructor(int8, dim) {
    this.v = int8;
    this.dim = dim;
    this.n = int8.length / dim;
  }
  vector(i) {
    return this.v.subarray(i * this.dim, (i + 1) * this.dim);
  }
  /** Cosine similarity of a float query (unit length) against every paper. */
  scores(q) {
    const out = new Float32Array(this.n);
    const { v, dim } = this;
    for (let i = 0; i < this.n; i++) {
      let s = 0;
      const o = i * dim;
      for (let j = 0; j < dim; j++) s += v[o + j] * q[j];
      out[i] = s / 127;
    }
    return out;
  }
  queryFromPaper(i) {
    const q = Float32Array.from(this.vector(i), (x) => x / 127);
    const norm = Math.hypot(...q) || 1;
    return q.map((x) => x / norm);
  }
}

/** Okapi BM25 over title + abstract. */
export class BM25 {
  constructor(docs, { k1 = 1.4, b = 0.75 } = {}) {
    this.k1 = k1;
    this.b = b;
    this.docs = docs.map((d) => {
      const tf = new Map();
      for (const t of tokenize(d)) tf.set(t, (tf.get(t) || 0) + 1);
      return { tf, len: [...tf.values()].reduce((a, c) => a + c, 0) };
    });
    this.avg = this.docs.reduce((a, d) => a + d.len, 0) / Math.max(1, this.docs.length);
    this.df = new Map();
    for (const d of this.docs) for (const t of d.tf.keys()) this.df.set(t, (this.df.get(t) || 0) + 1);
  }
  scores(query) {
    const N = this.docs.length;
    const terms = [...new Set(tokenize(query))];
    const out = new Float32Array(N);
    for (const t of terms) {
      const df = this.df.get(t);
      if (!df) continue;
      const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
      this.docs.forEach((d, i) => {
        const f = d.tf.get(t);
        if (f) out[i] += (idf * f * (this.k1 + 1)) / (f + this.k1 * (1 - this.b + (this.b * d.len) / this.avg));
      });
    }
    return out;
  }
}

/** Min-max normalise to [0, 1]. */
export function normalize(arr) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const x of arr) { if (x < lo) lo = x; if (x > hi) hi = x; }
  const span = hi - lo || 1;
  return Float32Array.from(arr, (x) => (x - lo) / span);
}

/** Weighted fusion of dense and sparse scores; either side may be null. */
export function hybrid(dense, sparse, alpha = 0.75) {
  if (!dense) return normalize(sparse);
  if (!sparse) return normalize(dense);
  const d = normalize(dense);
  const s = normalize(sparse);
  return d.map((x, i) => alpha * x + (1 - alpha) * s[i]);
}

export function topK(scores, k, keep = () => true) {
  const idx = [];
  for (let i = 0; i < scores.length; i++) if (keep(i)) idx.push(i);
  idx.sort((a, b) => scores[b] - scores[a]);
  return idx.slice(0, k);
}

export function sentences(text) {
  return text.match(/[^.!?]+(?:[.!?]+(?=\s|$)|$)/g)?.map((s) => s.trim()).filter(Boolean) || [text];
}

/** Index of the abstract sentence that best matches the query (keyword overlap). */
export function bestSentenceByKeywords(text, query) {
  const q = new Set(tokenize(query));
  const sents = sentences(text);
  let best = 0;
  let bestScore = -1;
  sents.forEach((s, i) => {
    const toks = tokenize(s);
    const score = toks.filter((t) => q.has(t)).length / Math.sqrt(toks.length || 1);
    if (score > bestScore) { bestScore = score; best = i; }
  });
  return { sentences: sents, best };
}

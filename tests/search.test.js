import { test } from 'node:test';
import assert from 'node:assert/strict';
import { BM25, DenseIndex, hybrid, normalize, topK, sentences, bestSentenceByKeywords, tokenize } from '../src/search.js';

test('tokenize drops stopwords and short tokens', () => {
  assert.deepEqual(tokenize('We propose a new Retrieval-Augmented model for QA'), ['propose', 'retrieval-augmented', 'model']);
});

test('BM25 ranks the matching document first', () => {
  const bm = new BM25(['diffusion models for video generation', 'graph neural networks for molecules', 'retrieval augmented generation']);
  const s = bm.scores('graph molecules');
  assert.equal(topK(s, 1)[0], 1);
});

test('dense index computes cosine on int8 vectors', () => {
  const dim = 4;
  const int8 = Int8Array.from([127, 0, 0, 0, 0, 127, 0, 0, 90, 90, 0, 0]);
  const idx = new DenseIndex(int8, dim);
  const s = idx.scores(Float32Array.from([1, 0, 0, 0]));
  assert.ok(Math.abs(s[0] - 1) < 1e-6);
  assert.ok(Math.abs(s[1]) < 1e-6);
  assert.equal(topK(s, 3).join(','), '0,2,1');
});

test('queryFromPaper returns a unit vector', () => {
  const idx = new DenseIndex(Int8Array.from([90, 90, 0]), 3);
  const q = idx.queryFromPaper(0);
  assert.ok(Math.abs(Math.hypot(...q) - 1) < 1e-6);
});

test('hybrid falls back to whichever signal exists and blends both', () => {
  const d = Float32Array.from([0.9, 0.1, 0.5]);
  const s = Float32Array.from([0, 10, 0]);
  assert.deepEqual([...hybrid(null, s)], [...normalize(s)]);
  const h = hybrid(d, s, 0.5);
  assert.ok(h[1] > h[2]);
});

test('topK respects the filter', () => {
  assert.deepEqual(topK(Float32Array.from([5, 4, 3, 2]), 2, (i) => i % 2 === 1), [1, 3]);
});

test('sentence split and best-sentence highlight', () => {
  const t = 'We study cats. Our method improves retrieval for medical QA by 12%. Code is released.';
  assert.equal(sentences(t).length, 3);
  assert.equal(bestSentenceByKeywords(t, 'medical retrieval').best, 1);
});

// Runs the sentence-embedding model off the main thread.
// Same model as the offline index (all-MiniLM-L6-v2), so queries and papers share one vector space.
import { pipeline } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';

let extractor;

async function load() {
  extractor = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2', {
    dtype: 'q8',
    progress_callback: (p) => {
      if (p.status === 'progress' && p.file?.endsWith('.onnx')) {
        self.postMessage({ type: 'progress', value: Math.round(p.progress) });
      }
    },
  });
  self.postMessage({ type: 'ready' });
}

self.onmessage = async ({ data }) => {
  try {
    const out = await extractor(data.texts, { pooling: 'mean', normalize: true });
    const dim = out.dims.at(-1);
    const vectors = data.texts.map((_, i) => Array.from(out.data.subarray(i * dim, (i + 1) * dim)));
    self.postMessage({ type: 'result', id: data.id, vectors });
  } catch (e) {
    self.postMessage({ type: 'error', id: data.id, message: String(e) });
  }
};

load().catch((e) => self.postMessage({ type: 'failed', message: String(e) }));

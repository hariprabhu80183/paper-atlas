<div align="center">

# 🧭 Paper Atlas

**Search recent AI research by meaning, not keywords, and see the whole field as a map.**
A retrieval system for arXiv AI papers, with a language model that runs entirely in your browser.

### [▶ Live demo](https://paper-atlas-nu.vercel.app)

[![CI](https://github.com/hariprabhu80183/paper-atlas/actions/workflows/ci.yml/badge.svg)](https://github.com/hariprabhu80183/paper-atlas/actions/workflows/ci.yml)
[![Index](https://github.com/hariprabhu80183/paper-atlas/actions/workflows/build-index.yml/badge.svg)](https://github.com/hariprabhu80183/paper-atlas/actions/workflows/build-index.yml)
![Transformers.js](https://img.shields.io/badge/transformers.js-in--browser-ffcc4d?logo=huggingface&logoColor=black)
![Sentence Transformers](https://img.shields.io/badge/MiniLM--L6--v2-embeddings-7c9cff)
![License](https://img.shields.io/badge/license-MIT-green)

<img src="docs/screenshot.png" alt="Paper Atlas" width="100%">

</div>

---

## What it does

Type *"making LLMs cite their sources reliably"* and Paper Atlas finds papers on attribution, grounding and
citation generation, even when they never use your exact words. Then it:

- **ranks** results with **hybrid retrieval**: 75% dense cosine similarity + 25% BM25, each min-max normalised
- **highlights** the abstract sentence that best answers your query (extractive, also embedding-based)
- **plots** every paper on a 2D **topic map**, with your query as a ★ and its top hits linked to it
- **names** each topic automatically with **c-TF-IDF** (the BERTopic trick)
- lets you **click any paper** to find *more like it*, or filter by arXiv category or topic

No server and no API keys. The query encoder (all-MiniLM-L6-v2, int8) runs in a **Web Worker** via transformers.js,
and the paper vectors are a static 384-dim int8 file.

## 🏗 Architecture

```mermaid
flowchart LR
    subgraph Offline["GitHub Actions · weekly"]
      A[arXiv API<br/>cs.LG · cs.CL · cs.CV<br/>cs.AI · cs.IR · stat.ML] --> B[Sentence-Transformers<br/>all-MiniLM-L6-v2]
      B --> C[UMAP → 2D map]
      B --> D[k-means → topics<br/>c-TF-IDF labels]
      B --> E[int8 quantisation]
      C & D & E --> F[(papers.json<br/>embeddings.bin)]
    end
    F -->|static files| G
    subgraph Browser["Browser · Vercel static site"]
      Q[Query] --> W[Web Worker<br/>transformers.js MiniLM]
      W --> H[Dense cosine]
      Q --> I[BM25]
      H & I --> J[Hybrid fusion → top-k]
      J --> K[Results + highlighted sentence]
      J --> L[Canvas topic map]
      G[Index] --> H & I & L
    end
```

### Design decisions

| Decision | Why |
|---|---|
| **Same model offline and in the browser** | Query and paper vectors must share one embedding space. The pipeline uses `sentence-transformers/all-MiniLM-L6-v2` and the browser uses its ONNX export `Xenova/all-MiniLM-L6-v2` |
| **int8 vectors** | 4× smaller than float32, with almost no change in ranking for cosine similarity on unit vectors |
| **Hybrid instead of dense only** | Dense retrieval misses exact terms (model names, acronyms like *LoRA*). BM25 catches them, and fusion gets the best of both |
| **Keyword mode while the model loads** | Search works instantly with BM25, then upgrades to semantic search when the ~23 MB model is cached |
| **Web Worker** | Model inference never blocks the UI thread or the map |
| **c-TF-IDF topic names** | Treats each cluster as one document, so labels show what makes a topic *distinctive* rather than just frequent |

## 🚀 Run locally

```bash
git clone https://github.com/hariprabhu80183/paper-atlas.git && cd paper-atlas
npx serve .                                  # open http://localhost:3000
npm test                                     # retrieval unit tests (BM25, int8 cosine, fusion)

# rebuild the index yourself
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r pipeline/requirements.txt
python pipeline/build_index.py --per-category 250
```

## 🗂 Structure

```
pipeline/build_index.py   # arXiv fetch → embed → UMAP → k-means → c-TF-IDF → int8 export
public/data/              # papers.json + embeddings.bin (rebuilt weekly by CI)
src/search.js             # DenseIndex (int8 cosine), BM25, hybrid fusion, sentence highlighting
src/embedder.worker.js    # transformers.js query encoder in a Web Worker
src/app.js                # UI + canvas map (zoom, pan, hover, click for similar)
tests/search.test.js
```

## 🛣 Roadmap

- [ ] Cross-encoder re-ranking of the top 20 (ms-marco-MiniLM) in the browser
- [ ] Retrieval evaluation: nDCG@10 on a hand-labelled query set
- [ ] "Ask" mode: generate an answer grounded in the retrieved abstracts, with citations
- [ ] Timeline view of how topics grow week over week

---

<div align="center">
Built by <a href="https://www.linkedin.com/in/hari-prabhu-naraharisetty-46572b336">Hari Prabhu Naraharisetty</a> · B.Tech AI & Data Science, KL University · data © arXiv contributors
</div>

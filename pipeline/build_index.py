"""Build the Paper Atlas search index.

1. Fetch recent papers from the arXiv API (cs.LG, cs.CL, cs.CV, cs.AI, cs.IR, stat.ML).
2. Embed title + abstract with all-MiniLM-L6-v2. The browser uses the same model
   (via transformers.js), so queries and papers share one vector space.
3. Project to 2D with UMAP, cluster with k-means, and name each cluster with c-TF-IDF.
4. Write int8-quantised vectors + metadata to public/data/ for the static site.

Run:  python pipeline/build_index.py               (real run, needs internet)
      python pipeline/build_index.py --offline     (synthetic data + TF-IDF embedder, for tests)
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

CATEGORIES = ["cs.LG", "cs.CL", "cs.CV", "cs.AI", "cs.IR", "stat.ML"]
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 384
OUT = Path(__file__).resolve().parent.parent / "public" / "data"


def fetch_category(cat: str, n: int) -> list[dict]:
    papers, start, page = [], 0, 100
    while start < n:
        q = urllib.parse.urlencode(
            {"search_query": f"cat:{cat}", "sortBy": "submittedDate", "sortOrder": "descending",
             "start": start, "max_results": min(page, n - start)}
        )
        req = urllib.request.Request(f"https://export.arxiv.org/api/query?{q}", headers={"User-Agent": "paper-atlas/1.0"})
        root = ET.fromstring(urllib.request.urlopen(req, timeout=60).read())
        entries = root.findall(f"{ATOM}entry")
        if not entries:
            break
        for e in entries:
            pid = e.findtext(f"{ATOM}id").rsplit("/abs/", 1)[-1]
            papers.append({
                "id": re.sub(r"v\d+$", "", pid),
                "title": " ".join(e.findtext(f"{ATOM}title").split()),
                "abstract": " ".join(e.findtext(f"{ATOM}summary").split()),
                "authors": [a.findtext(f"{ATOM}name") for a in e.findall(f"{ATOM}author")],
                "date": e.findtext(f"{ATOM}published")[:10],
                "category": e.find(f"{ARXIV}primary_category").get("term"),
            })
        start += page
        time.sleep(3.1)  # arXiv API etiquette: max 1 request / 3 s
    return papers


def fetch_all(per_cat: int) -> list[dict]:
    seen, out = set(), []
    for cat in CATEGORIES:
        for p in fetch_category(cat, per_cat):
            if p["id"] not in seen:
                seen.add(p["id"])
                out.append(p)
        print(f"  {cat}: total unique so far {len(out)}")
    return out


def synthetic(n: int = 240, seed: int = 0) -> list[dict]:
    """Offline corpus with clear topical structure, for tests and CI."""
    rng = np.random.default_rng(seed)
    topics = {
        "cs.CL": "language model transformer tokens instruction tuning reasoning prompt llm text",
        "cs.CV": "image vision diffusion segmentation pixels detection video generation",
        "cs.LG": "graph neural network optimization gradient training convergence federated",
        "cs.IR": "retrieval search ranking embeddings recommendation query documents rag",
        "stat.ML": "bayesian inference uncertainty gaussian process posterior sampling causal",
        "cs.AI": "agent planning reinforcement learning reward policy robot environment",
    }
    out = []
    for i in range(n):
        cat = list(topics)[i % len(topics)]
        words = rng.choice(topics[cat].split(), 12).tolist() + rng.choice(" ".join(topics.values()).split(), 3).tolist()
        out.append({
            "id": f"2612.{i:05d}", "title": f"A study of {' '.join(words[:4])}", "abstract": " ".join(words) + ".",
            "authors": ["A. Author", "B. Author"], "date": "2026-12-01", "category": cat,
        })
    return out


def embed(texts: list[str], offline: bool) -> np.ndarray:
    if offline:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        x = TfidfVectorizer().fit_transform(texts)
        k = min(DIM, x.shape[1] - 1, x.shape[0] - 1)
        v = TruncatedSVD(k, random_state=0).fit_transform(x)
        v = np.pad(v, ((0, 0), (0, DIM - k)))
    else:
        from sentence_transformers import SentenceTransformer

        v = SentenceTransformer(MODEL).encode(texts, batch_size=64, show_progress_bar=True)
    v = np.asarray(v, dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


GENERIC = set("""model models data learning method methods approach approaches propose proposed results paper
task tasks performance based using new framework existing show shows work state art training trained novel
large significant significantly effective efficient improve improves improved improvement achieve achieves
demonstrate experiments experimental evaluation benchmark benchmarks dataset datasets problem problems study
outperforms strong recent various different specific multiple key challenges challenging introduce present
analysis use used high low end non level time given provide provides general generalization prior make
including like however remains code available publicly""".split())


def _clean(text: str) -> str:
    text = re.sub(r"\$[^$]*\$", " ", text)  # inline LaTeX
    return re.sub(r"\\[a-zA-Z]+", " ", text)  # \commands


def cluster_labels(texts: list[str], labels: np.ndarray, k: int, top: int = 3) -> list[str]:
    """c-TF-IDF: treat each cluster as one document and take its most distinctive terms."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

    texts = [_clean(t) for t in texts]

    docs = [" ".join(t for t, lab in zip(texts, labels) if lab == c) for c in range(k)]
    cv = CountVectorizer(stop_words=list(ENGLISH_STOP_WORDS | GENERIC), ngram_range=(1, 2), min_df=2, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z-]{2,}\b")
    tf = cv.fit_transform(docs).toarray().astype(float)
    tf = tf / np.maximum(tf.sum(1, keepdims=True), 1)
    idf = np.log(1 + tf.shape[0] / np.maximum((tf > 0).sum(0), 1))
    score = tf * idf
    vocab = np.array(cv.get_feature_names_out())
    names = []
    for row in score:
        picked: list[str] = []
        for term in vocab[np.argsort(-row)]:
            if any(term in p or p in term for p in picked):
                continue
            picked.append(term)
            if len(picked) == top:
                break
        names.append(" · ".join(picked))
    return names


def build(papers: list[dict], offline: bool, k: int) -> dict:
    from sklearn.cluster import KMeans
    import umap

    texts = [f"{p['title']}. {p['abstract']}" for p in papers]
    vecs = embed(texts, offline)
    xy = umap.UMAP(n_neighbors=15, min_dist=0.08, metric="cosine", random_state=42).fit_transform(vecs)
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    k = min(k, max(2, len(papers) // 15))
    labels = KMeans(k, n_init=10, random_state=42).fit_predict(vecs)
    names = cluster_labels(texts, labels, k)

    OUT.mkdir(parents=True, exist_ok=True)
    np.clip(np.round(vecs * 127), -127, 127).astype(np.int8).tofile(OUT / "embeddings.bin")
    meta = {
        "built": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "model": MODEL,
        "dim": DIM,
        "count": len(papers),
        "offline": offline,
        "clusters": [{"id": c, "name": names[c], "size": int((labels == c).sum())} for c in range(k)],
        "papers": [
            {**p, "authors": p["authors"][:4] + (["et al."] if len(p["authors"]) > 4 else []),
             "x": round(float(x), 4), "y": round(float(y), 4), "c": int(c)}
            for p, (x, y), c in zip(papers, xy, labels)
        ],
    }
    (OUT / "papers.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-category", type=int, default=250)
    ap.add_argument("--clusters", type=int, default=16)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    papers = synthetic() if args.offline else fetch_all(args.per_category)
    print(f"Fetched {len(papers)} papers")
    meta = build(papers, args.offline, args.clusters)
    print(f"Wrote {meta['count']} papers, {len(meta['clusters'])} clusters to {OUT}")
    for c in meta["clusters"]:
        print(f"  [{c['size']:>4}] {c['name']}")


if __name__ == "__main__":
    main()

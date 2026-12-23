from __future__ import annotations
import os, json, re
from typing import List, Dict, Any, Optional, Callable
import numpy as np
import faiss

from .utils import load_config, ensure_dir, read_jsonl

DOCSTORE_FILE = "docstore.json"
INDEX_FILE = "faiss.index"


def _load_embedder(model_name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


def _tok(s: str) -> List[str]:
    return re.findall(r"\w+", s.lower())


def build_faiss_index(config_path: str, chunks_jsonl: str, index_dir: str) -> None:
    cfg = load_config(config_path)
    ecfg = cfg["embeddings"]
    model_name = ecfg["model_name"]
    batch_size = int(ecfg.get("batch_size", 64))
    normalize = bool(ecfg.get("normalize", True))

    ensure_dir(index_dir)
    chunks = read_jsonl(chunks_jsonl)
    chunks = [c for c in chunks if c.get("text")]

    texts = [c["text"] for c in chunks]
    meta = [{"chunk_id": c["chunk_id"], "source": c["source"], "meta": c.get("meta", {})} for c in chunks]

    embedder = _load_embedder(model_name)
    emb = embedder.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True)

    if normalize:
        faiss.normalize_L2(emb)

    d = emb.shape[1]
    index = faiss.IndexFlatIP(d)  # cosine if normalized
    index.add(emb.astype(np.float32))

    faiss.write_index(index, os.path.join(index_dir, INDEX_FILE))
    with open(os.path.join(index_dir, DOCSTORE_FILE), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def load_index(config_path: str, index_dir: str):
    cfg = load_config(config_path)
    ecfg = cfg["embeddings"]
    embedder = _load_embedder(ecfg["model_name"])
    normalize = bool(ecfg.get("normalize", True))
    index = faiss.read_index(os.path.join(index_dir, INDEX_FILE))
    with open(os.path.join(index_dir, DOCSTORE_FILE), "r", encoding="utf-8") as f:
        docstore = json.load(f)
    return embedder, normalize, index, docstore, cfg


def retrieve(embedder, normalize: bool, index, docstore: List[Dict[str, Any]], query: str, top_k: int) -> List[Dict[str, Any]]:
    q = embedder.encode([query], convert_to_numpy=True).astype(np.float32)
    if normalize:
        faiss.normalize_L2(q)
    scores, ids = index.search(q, top_k)
    out = []
    for s, idx in zip(scores[0].tolist(), ids[0].tolist()):
        if idx < 0 or idx >= len(docstore):
            continue
        item = dict(docstore[idx])
        item["score"] = float(s)
        out.append(item)
    return out


class Searcher:
    """Loads models, index and chunk texts ONCE; serves dense / bm25 / hybrid / rerank search."""
    MODES = ("dense", "bm25", "hybrid", "rerank")

    def __init__(self, config_path: str, index_dir: str, chunks_path: str,
                 embedder=None, rerank_fn: Optional[Callable] = None):
        cfg = load_config(config_path)
        rcfg, ecfg = cfg.get("retrieval", {}), cfg["embeddings"]
        self.default_mode = rcfg.get("mode", "hybrid")
        self.pool = int(rcfg.get("pool", 30))
        self.rrf_k = int(rcfg.get("rrf_k", 60))
        self.reranker_name = rcfg.get("reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.normalize = bool(ecfg.get("normalize", True))
        self.embedder = embedder or _load_embedder(ecfg["model_name"])
        self.index = faiss.read_index(os.path.join(index_dir, INDEX_FILE))
        with open(os.path.join(index_dir, DOCSTORE_FILE), "r", encoding="utf-8") as f:
            self.docstore = json.load(f)
        by_id = {c["chunk_id"]: c.get("text", "") for c in read_jsonl(chunks_path)}
        self.texts = [by_id.get(d["chunk_id"], "") for d in self.docstore]  # aligned with FAISS ids
        self._bm25 = None
        self._rerank_fn = rerank_fn
        self._qcache: Dict[str, np.ndarray] = {}

    # ---- primitives -------------------------------------------------------
    def _qvec(self, q: str) -> np.ndarray:
        if q not in self._qcache:
            if len(self._qcache) > 256:
                self._qcache.clear()
            v = np.asarray(self.embedder.encode([q], convert_to_numpy=True), dtype="float32")
            if self.normalize:
                faiss.normalize_L2(v)
            self._qcache[q] = v
        return self._qcache[q]

    def _dense(self, q: str, k: int):
        s, i = self.index.search(self._qvec(q), k)
        return [(int(j), float(x)) for j, x in zip(i[0], s[0]) if j >= 0]

    def dense_top(self, q: str) -> float:
        h = self._dense(q, 1)
        return h[0][1] if h else 0.0

    def _bm25_search(self, q: str, k: int):
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi
            self._bm25 = BM25Okapi([_tok(t) for t in self.texts])
        s = self._bm25.get_scores(_tok(q))
        return [(int(j), float(s[j])) for j in np.argsort(-s)[:k] if s[j] > 0]

    def _hybrid(self, q: str, k: int):
        fused: Dict[int, float] = {}
        for ranked in (self._dense(q, self.pool), self._bm25_search(q, self.pool)):
            for rank, (idx, _) in enumerate(ranked, 1):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]

    def _rerank(self, q: str, k: int):
        cand = self._hybrid(q, self.pool)
        if self._rerank_fn is None:
            from sentence_transformers import CrossEncoder
            ce = CrossEncoder(self.reranker_name)
            self._rerank_fn = lambda pairs: ce.predict(pairs, show_progress_bar=False)
        scores = self._rerank_fn([(q, self.texts[i]) for i, _ in cand])
        order = sorted(zip(cand, scores), key=lambda x: -float(x[1]))[:k]
        return [(i, float(s)) for (i, _), s in order]

    # ---- public -----------------------------------------------------------
    def search(self, query: str, top_k: int = 4, mode: Optional[str] = None) -> List[Dict[str, Any]]:
        mode = mode or self.default_mode
        fn = {"dense": self._dense, "bm25": self._bm25_search,
              "hybrid": self._hybrid, "rerank": self._rerank}.get(mode)
        if fn is None:
            raise ValueError(f"unknown mode {mode!r}; choose from {self.MODES}")
        out = []
        for idx, score in fn(query, top_k):
            item = dict(self.docstore[idx])
            item["score"], item["text"] = float(score), self.texts[idx]
            out.append(item)
        return out

"""Offline tests with stub models: python -m pytest -q   (or: python tests/test_pipeline.py)"""
import json, os, random, sys, tempfile, zlib
import numpy as np, faiss
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag_pipeline.retriever import Searcher, _tok
from rag_pipeline.rag import RAGEngine, build_prompt, IDK
from rag_pipeline.ingest import chunk_text, clean_text
from rag_pipeline.eval_retrieval import evaluate_mode, retrieval_table, abstention_sweep

CFG = """
embeddings: {model_name: stub, normalize: true}
retrieval: {mode: hybrid, top_k_default: 4, max_context_chars: 6500, pool: 20, rrf_k: 60, min_score: null}
llm: {provider: local}
prompt:
  system: "Answer only from context."
  template: |
    {system}
    Question: {question}
    Context:
    {context}
    Answer:
"""

class Stub:
    def encode(self, texts, **kw):
        X = np.zeros((len(texts), 2048), "float32")
        for r, t in enumerate(texts):
            for w in _tok(t):
                X[r, zlib.crc32(w.encode()) % 2048] += 1
        return X

class StubLLM:
    def __init__(self, limit=10**9): self.limit, self.last = limit, None
    def fits(self, p): return len(p) <= self.limit
    def generate(self, p, **kw): self.last = p; return "stub answer"

def make_env(tmp, min_score=None):
    rng = random.Random(0); vocab = [f"term{i}" for i in range(300)]
    chunks = [{"chunk_id": f"c{i}", "source": f"doc{i%7}.md", "text": " ".join(rng.sample(vocab, 50))} for i in range(80)]
    os.makedirs(f"{tmp}/idx"); open(f"{tmp}/chunks.jsonl", "w").write("\n".join(json.dumps(c) for c in chunks))
    emb = Stub().encode([c["text"] for c in chunks]); faiss.normalize_L2(emb)
    ix = faiss.IndexFlatIP(emb.shape[1]); ix.add(emb); faiss.write_index(ix, f"{tmp}/idx/faiss.index")
    json.dump([{"chunk_id": c["chunk_id"], "source": c["source"], "meta": {}} for c in chunks], open(f"{tmp}/idx/docstore.json", "w"))
    cfg = CFG.replace("min_score: null", f"min_score: {min_score}" if min_score is not None else "min_score: null")
    open(f"{tmp}/cfg.yaml", "w").write(cfg)
    s = Searcher(f"{tmp}/cfg.yaml", f"{tmp}/idx", f"{tmp}/chunks.jsonl", embedder=Stub(),
                 rerank_fn=lambda pairs: [len(set(_tok(q)) & set(_tok(d))) for q, d in pairs])
    ev = [{"question": " ".join(rng.sample(c["text"].split(), 8)), "gold_ids": [c["chunk_id"]]} for c in chunks[:40]]
    return chunks, s, ev

def test_all_modes_find_gold():
    with tempfile.TemporaryDirectory() as t:
        _, s, ev = make_env(t)
        for m in Searcher.MODES:
            r = evaluate_mode(s, m, ev)
            assert sum(x["r5"] for x in r["rows"]) / len(ev) > 0.9, m
        assert "Recall@5" in retrieval_table([evaluate_mode(s, m, ev) for m in ("dense", "hybrid")])

def test_prompt_budget_and_order():
    hits = [{"source": "a.md", "chunk_id": f"c{i}", "text": "x" * 400} for i in range(5)]
    p, used = build_prompt("{system}\nQ: {question}\nC:\n{context}", "SYS", "why?", hits, 1000)
    assert len(used) == 2 and p.index("Q: why?") < p.index("[source:a.md#c0]")
    p, used = build_prompt("{system}\nQ: {question}\nC:\n{context}", "SYS", "why?", hits, 10**6, fits=lambda x: len(x) < 900)
    assert 1 <= len(used) < 5 and len(p) < 900 or len(used) == 1

def test_engine_answer_and_abstain():
    with tempfile.TemporaryDirectory() as t:
        chunks, s, ev = make_env(t)
        llm = StubLLM(); eng = RAGEngine(f"{t}/cfg.yaml", searcher=s, llm=llm)
        out = eng.answer(ev[0]["question"], mode="hybrid")
        assert out["answer"] == "stub answer" and not out["abstained"] and "Question:" in llm.last
        assert llm.last.index("Question:") < llm.last.index("Context:")
        eng2 = RAGEngine(f"{t}/cfg.yaml", searcher=s, llm=llm); eng2.cfg["retrieval"]["min_score"] = 0.99
        assert eng2.answer("zzzz qqqq unrelated")["answer"] == IDK
        sweep = abstention_sweep(s, ev, [{"question": "zzzz qqqq unrelated words"}], [0.1, 0.5])
        assert sweep.count("|") > 6

def test_chunking_and_cleaning():
    doc = "---\ntitle: x\n---\n{{< note >}}Hello\n\n" + "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(10))
    clean = clean_text(doc); assert "title:" not in clean and "{{" not in clean
    ch = chunk_text(clean, 900, 150, 50)
    assert len(ch) > 1 and all(len(c) <= 900 for c in ch) and sum(c.endswith("word") for c in ch) >= len(ch) - 1

def test_api_ignores_client_paths(monkeypatch=None):
    from fastapi.testclient import TestClient
    import app.api as api
    class E:
        def answer(self, q, top_k=4, mode=None): return {"answer": q, "mode": mode, "top_k": top_k}
    api.get_engine = lambda: E()
    c = TestClient(api.app)
    assert c.get("/health").json() == {"status": "ok"}
    r = c.post("/ask", json={"question": "hi", "mode": "bm25", "index_dir": "/etc"}).json()
    assert r["mode"] == "bm25"
    assert c.post("/ask", json={"question": "hi", "mode": "nope"}).status_code == 422

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("PASS", n)

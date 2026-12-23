# Technical Knowledge Retrieval (RAG) with Measured Retrieval Quality

A retrieval-augmented question-answering system over technical documentation. It supports dense (FAISS), keyword (BM25), hybrid and cross-encoder-reranked retrieval, answers only from retrieved context, and says "I don't know" when the evidence is weak. The repo includes an evaluation harness so retrieval changes can be measured instead of guessed.

## Results

Corpus: 415 Markdown files from the Kubernetes documentation (`concepts/` and `tasks/`), cut into 5,870 chunks.
Evaluation set: 55 answerable queries and 30 out-of-corpus queries (see *Evaluation method*).

| Retrieval mode | Recall@1 | Recall@5 [95% CI] | Recall@10 | MRR@10 | nDCG@10 | p50 latency | p95 latency |
|---|---|---|---|---|---|---|---|
| Dense (FAISS) | 0.418 | 0.709 [0.582, 0.818] | 0.818 | 0.545 | 0.610 | 7 ms | 9 ms |
| BM25 | 0.455 | 0.782 [0.655, 0.891] | 0.836 | 0.597 | 0.656 | 17 ms | 25 ms |
| Hybrid (RRF) | 0.473 | 0.800 [0.691, 0.891] | 0.873 | 0.613 | 0.677 | 17 ms | 24 ms |
| Hybrid + cross-encoder rerank | 0.764 | 0.945 [0.873, 1.000] | 0.964 | 0.840 | 0.871 | 794 ms | 1070 ms |

Paired bootstrap, Recall@5 difference vs. dense: BM25 +0.073 (95% CI [-0.073, +0.218]), hybrid +0.091 ([0.000, +0.182]), rerank +0.236 ([+0.127, +0.345]).

**Reading the table**
- Reranking is the only improvement that is clearly outside the noise. It costs roughly 0.8 s per query on a laptop CPU (retrieval only, generation excluded).
- BM25 and hybrid are better than dense by a few points, but with 55 queries the intervals overlap, so treat that as a direction, not a finding.

**Abstention.** Refusing to answer when the top dense similarity is below a threshold:

| min_score | refuses out-of-corpus queries | wrongly refuses answerable queries |
|---|---|---|
| 0.35 | 23% | 2% |
| 0.40 | 50% | 4% |
| 0.45 | 67% | 9% |
| 0.50 | 97% | 15% |

Full output: [`docs/retrieval_results.md`](docs/retrieval_results.md).

## Evaluation method and limitations
- Each answerable query has one gold chunk. Questions were drafted from chunks by `flan-t5-large`, then screened and edited with Claude assistance (55 of 100 kept, 20 reworded). I spot-checked 15 of the 55 by hand; 2 were flawed and were fixed. The remaining 40 were not individually re-checked.
- The 30 out-of-corpus questions were written with Claude assistance and are clearly off-topic (databases, frontend, cloud services). Abstention results are therefore optimistic, and the threshold was tuned on the same set it is reported on.
- A different chunk may also answer a question; those hits count as misses for every method alike, so absolute recall is understated.
- The Kubernetes docs change over time. Corpus version used: `6bb39a91f6ba9287f752d4b8e71edf7ea553d748`.
- Chunking is character-based with boundary snapping at the chunk end only; many chunks start mid-sentence. Improving this is the next planned change.
- Answer generation (flan-t5-base by default) is **not** evaluated here. These numbers measure retrieval and abstention only.

## Architecture
```
Documents (PDF / TXT / MD / CSV / JSON / HTML)
   -> clean + chunk (rag_pipeline/ingest.py)
   -> embeddings (Sentence-Transformers) -> FAISS index
Query -> dense | BM25 | hybrid (RRF) | rerank (cross-encoder) -> top-k chunks
   -> prompt (question + instructions first, context trimmed to the model's window)
   -> LLM (local flan-t5 / OpenAI / Anthropic) -> answer with [source:file#chunk] citations
```
Models and the index are loaded once per process (`RAGEngine`), not per request.

## Quick start
```bash
pip install -r requirements.txt

# 1. Get the public corpus (needs git; on Windows use a short path)
bash scripts/fetch_corpus.sh

# 2. Build the index
python -m rag_pipeline.ingest --input_dir data/raw/k8s-website/content/en/docs --out_dir data/processed --index_dir data/index

# 3. Run the UI or the API
python -m streamlit run app/streamlit_app.py
uvicorn app.api:app --port 8000        # POST /ask {"question": "...", "mode": "hybrid"}

# 4. Reproduce the evaluation
python -m rag_pipeline.eval_retrieval --eval data/eval/eval.jsonl
```
Retrieval mode, abstention threshold and the LLM provider are set in `config/config.yaml`.

## Repository layout
```
app/            Streamlit UI and FastAPI service
config/         YAML configuration
rag_pipeline/   ingest, retriever (Searcher), rag (RAGEngine), llm, metrics, eval_retrieval, make_eval_set, review_eval
data/eval/      evaluation set (eval.jsonl)
docs/           measured results
scripts/        corpus download
tests/          offline tests with stub models: python tests/test_pipeline.py
```

## Status
- A `Dockerfile` is included but has not been built or deployed yet.
- Planned: boundary-aware chunking and re-evaluation, evaluating generated answers (faithfulness), deployment.

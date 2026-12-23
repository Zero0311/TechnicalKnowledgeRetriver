"""Retrieval + abstention evaluation against gold chunk ids.

python -m rag_pipeline.eval_retrieval --eval data/eval/eval.jsonl
eval.jsonl lines: {"question": "...", "gold_ids": ["<chunk_id>", ...]}
Questions with "gold_ids": [] are UNANSWERABLE (not covered by the corpus); they are used
only for the abstention sweep.
"""
import argparse, json, os, statistics, time
from .metrics import recall_at_k, mrr_at_k, ndcg_at_k, bootstrap_ci, paired_bootstrap
from .retriever import Searcher
from .utils import read_jsonl


def evaluate_mode(searcher, mode, answerable, kmax=10):
    rows, lat = [], []
    for ex in answerable:
        t = time.perf_counter()
        ranked = [h["chunk_id"] for h in searcher.search(ex["question"], top_k=kmax, mode=mode)]
        lat.append((time.perf_counter() - t) * 1000)
        g = set(ex["gold_ids"])
        rows.append({"r1": recall_at_k(ranked, g, 1), "r5": recall_at_k(ranked, g, 5),
                     "r10": recall_at_k(ranked, g, 10), "mrr": mrr_at_k(ranked, g, 10),
                     "ndcg": ndcg_at_k(ranked, g, 10)})
    lat.sort()
    return {"mode": mode, "rows": rows, "p50": statistics.median(lat),
            "p95": lat[int(0.95 * (len(lat) - 1))]}


def retrieval_table(results):
    mean = lambda r, k: sum(x[k] for x in r["rows"]) / len(r["rows"])
    out = ["| Mode | Recall@1 | Recall@5 [95% CI] | Recall@10 | MRR@10 | nDCG@10 | p50 ms | p95 ms |",
           "|---|---|---|---|---|---|---|---|"]
    for r in results:
        lo, hi = bootstrap_ci([x["r5"] for x in r["rows"]])
        out.append(f"| {r['mode']} | {mean(r,'r1'):.3f} | {mean(r,'r5'):.3f} [{lo:.3f}, {hi:.3f}] | "
                   f"{mean(r,'r10'):.3f} | {mean(r,'mrr'):.3f} | {mean(r,'ndcg'):.3f} | {r['p50']:.1f} | {r['p95']:.1f} |")
    base = results[0]
    for r in results[1:]:
        d, lo, hi = paired_bootstrap([x["r5"] for x in base["rows"]], [x["r5"] for x in r["rows"]])
        out.append(f"\nRecall@5 {r['mode']} minus {base['mode']}: {d:+.3f} (95% CI [{lo:+.3f}, {hi:+.3f}])")
    return "\n".join(out)


def abstention_sweep(searcher, answerable, unanswerable, thresholds):
    a = [searcher.dense_top(e["question"]) for e in answerable]
    u = [searcher.dense_top(e["question"]) for e in unanswerable]
    out = ["| min_score | abstains on unanswerable | wrongly abstains on answerable |", "|---|---|---|"]
    for t in thresholds:
        out.append(f"| {t:.2f} | {sum(x < t for x in u)/len(u):.2f} | {sum(x < t for x in a)/len(a):.2f} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--index_dir", default="data/index")
    ap.add_argument("--chunks", default="data/processed/chunks.jsonl")
    ap.add_argument("--eval", required=True)
    ap.add_argument("--modes", default="dense,bm25,hybrid,rerank")
    ap.add_argument("--thresholds", default="0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5")
    ap.add_argument("--out", default="results/retrieval.md")
    a = ap.parse_args()

    ev = read_jsonl(a.eval)
    answerable = [e for e in ev if e.get("gold_ids")]
    unanswerable = [e for e in ev if not e.get("gold_ids")]
    s = Searcher(a.config, a.index_dir, a.chunks)
    results = [evaluate_mode(s, m, answerable) for m in a.modes.split(",")]
    md = f"{len(s.texts)} chunks | {len(answerable)} answerable, {len(unanswerable)} unanswerable queries\n\n"
    md += retrieval_table(results)
    if unanswerable:
        md += "\n\nAbstention sweep (dense cosine of top-1 chunk):\n\n"
        md += abstention_sweep(s, answerable, unanswerable, [float(x) for x in a.thresholds.split(",")])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w", encoding="utf-8").write(md)
    print(md)


if __name__ == "__main__":
    main()

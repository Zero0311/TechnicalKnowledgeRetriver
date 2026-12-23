"""Hand-verify generated questions against the chunk they came from.

python -m rag_pipeline.review_eval --raw eval_raw.jsonl --out data/eval/eval.jsonl --drop 4,15,22
python -m rag_pipeline.review_eval --out data/eval/eval.jsonl --add-unanswerable unanswerable.txt

Keys: k = keep   d = drop   e = edit the question, then keep   q = quit (progress is saved; rerun to resume)
"""
import argparse, json, os, re

def read(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []

def clean_q(q):
    return re.sub(r"^(output|question)\s*:\s*", "", q.strip(), flags=re.I)

def append(path, row):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw"); ap.add_argument("--chunks", default="data/processed/chunks.jsonl")
    ap.add_argument("--out", default="data/eval/eval.jsonl")
    ap.add_argument("--drop", default="", help="comma-separated line numbers of --raw to skip")
    ap.add_argument("--add-unanswerable", help="text file, one out-of-corpus question per line")
    a = ap.parse_args()

    if a.add_unanswerable:
        qs = [l.strip() for l in open(a.add_unanswerable, encoding="utf-8") if l.strip()]
        for q in qs:
            append(a.out, {"question": clean_q(q), "gold_ids": [], "verified": True})
        print(f"added {len(qs)} unanswerable questions to {a.out}"); return

    raw = read(a.raw); chunks = {c["chunk_id"]: c for c in read(a.chunks)}
    drop = {int(x) for x in a.drop.split(",") if x.strip()}
    prog = a.out + ".progress"
    seen = set(json.load(open(prog))) if os.path.exists(prog) else set()
    todo = [(i, ex) for i, ex in enumerate(raw, 1) if i not in drop and i not in seen]
    print(f"{len(todo)} to review ({len(drop)} pre-dropped, {len(seen)} already reviewed)")
    for n, (i, ex) in enumerate(todo, 1):
        c = chunks.get(ex["gold_ids"][0], {})
        print("\n" + "=" * 78 + f"\n[{n}/{len(todo)}] raw #{i}\nQUESTION: {clean_q(ex['question'])}")
        print(f"SOURCE:   {c.get('source')}\nCHUNK:\n{c.get('text', '')[:900]}\n" + "-" * 78)
        while True:
            k = input("k=keep  d=drop  e=edit  q=quit > ").strip().lower()
            if k in ("k", "d", "e", "q"): break
        if k == "q": break
        if k in ("k", "e"):
            q = clean_q(input("new question: ")) if k == "e" else clean_q(ex["question"])
            append(a.out, {"question": q, "gold_ids": ex["gold_ids"], "verified": True})
        seen.add(i); json.dump(sorted(seen), open(prog, "w"))
    kept = len(read(a.out))
    print(f"\n{kept} questions now in {a.out}")

if __name__ == "__main__":
    main()

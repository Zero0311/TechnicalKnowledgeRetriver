"""Generate a synthetic QA eval set from your chunks, then HAND-VERIFY ~50 of them.
python -m rag_pipeline.make_eval_set --chunks chunks.jsonl --n 150 --out eval_raw.jsonl
Uses Gemini if GEMINI_API_KEY is set, else Claude if ANTHROPIC_API_KEY is set, else local flan-t5.
"""
import argparse, json, os, random, re

PROMPT = ("Write ONE question that a user could ask which is answered by the passage below. "
          "Do NOT copy phrases from the passage; paraphrase and avoid its rare keywords. "
          "Reply with the question only.\n\nPassage:\n{text}")

def llm_fn():
    """Picks a question generator: Gemini (free key) > Claude > local flan-t5."""
    gem_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if gem_key:
        from google import genai
        import time
        client = genai.Client(vertexai=True, api_key=gem_key) if os.environ.get("GEMINI_VERTEX") == "1" else genai.Client(api_key=gem_key)
        model = os.environ.get("QGEN_MODEL", "gemini-3.5-flash")
        def gen(p):
            for attempt in range(4):                      # free tier is rate-limited: back off and retry
                try:
                    return client.models.generate_content(model=model, contents=p).text.strip()
                except Exception as e:
                    if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                        print(f"  rate-limited (attempt {attempt+1}/4), waiting {15*(attempt+1)}s: {str(e)[:120]}", flush=True)
                        time.sleep(15 * (attempt + 1)); continue
                    raise SystemExit(f"Gemini call failed (check key and QGEN_MODEL): {str(e)[:300]}")
            raise SystemExit("Still rate-limited after 4 tries: this model may have zero free quota. Try another model via QGEN_MODEL.")
        return gen
    if os.environ.get("ANTHROPIC_API_KEY"):
        import anthropic
        client, model = anthropic.Anthropic(), os.environ.get("QGEN_MODEL", "claude-haiku-5-5")
        return lambda p: client.messages.create(model=model, max_tokens=100,
            messages=[{"role": "user", "content": p}]).content[0].text.strip()
    # Local fallback. (transformers v5 removed the text2text pipeline, so load the model directly.)
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    import torch
    name = os.environ.get("QGEN_LOCAL_MODEL", "google/flan-t5-large")
    tok, mdl = AutoTokenizer.from_pretrained(name), AutoModelForSeq2SeqLM.from_pretrained(name).eval()
    def gen(p):
        x = tok(p, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            out = mdl.generate(**x, max_new_tokens=48, num_beams=4)
        return tok.decode(out[0], skip_special_tokens=True).strip()
    return gen

def has_verbatim_ngram(q, text, n=5):
    qt = re.findall(r"\w+", q.lower()); tt = " ".join(re.findall(r"\w+", text.lower()))
    return any(" ".join(qt[i:i + n]) in tt for i in range(len(qt) - n + 1))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True); ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--out", default="eval_raw.jsonl"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    chunks = [json.loads(l) for l in open(a.chunks, encoding="utf-8") if l.strip()]
    chunks = [c for c in chunks if len(c["text"].split()) >= 40]   # skip tiny chunks
    random.Random(a.seed).shuffle(chunks)
    gen, kept = llm_fn(), 0
    with open(a.out, "w", encoding="utf-8") as f:
        for c in chunks:
            if kept >= a.n: break
            q = gen(PROMPT.format(text=c["text"][:1500]))
            if len(q.split()) < 5 or has_verbatim_ngram(q, c["text"]): continue
            f.write(json.dumps({"question": q, "gold_ids": [c["chunk_id"]], "verified": False}) + "\n"); f.flush(); kept += 1
            print(f"{kept}/{a.n}: {q}", flush=True)
    print(f"wrote {kept} questions to {a.out}. Hand-check ~50 and set verified=true; drop bad ones.")

from __future__ import annotations
import time
from typing import Dict, Any, List, Optional, Callable, Tuple

from .retriever import Searcher
from .llm import build_llm
from .utils import load_config

IDK = "I don't know. The retrieved documents do not contain enough information to answer this."


def build_prompt(template: str, system: str, question: str, hits: List[Dict[str, Any]],
                 max_chars: int, fits: Optional[Callable[[str], bool]] = None) -> Tuple[str, List[Dict[str, Any]]]:
    """Fill the template; drop lowest-ranked chunks until the character budget AND the
    model's input window are respected. Question/instructions come BEFORE the context so a
    hard truncation can never cut them off."""
    blocks, used = [], 0
    for h in hits:
        b = f"[source:{h['source']}#{h['chunk_id']}]\n{h.get('text', '')}"
        if blocks and used + len(b) > max_chars:
            break
        blocks.append((h, b))
        used += len(b)
    while True:
        prompt = template.format(system=system, question=question,
                                 context="\n\n---\n\n".join(b for _, b in blocks))
        if fits is None or fits(prompt) or len(blocks) <= 1:
            return prompt, [h for h, _ in blocks]
        blocks.pop()


class RAGEngine:
    """Models, index and chunk texts are loaded once and reused across requests."""

    def __init__(self, config_path: str = "config/config.yaml", index_dir: str = "data/index",
                 chunks_path: str = "data/processed/chunks.jsonl",
                 searcher: Optional[Searcher] = None, llm=None):
        self.cfg = load_config(config_path)
        self.searcher = searcher or Searcher(config_path, index_dir, chunks_path)
        self._llm = llm

    @property
    def llm(self):
        if self._llm is None:
            self._llm = build_llm(self.cfg)
        return self._llm

    def answer(self, question: str, top_k: Optional[int] = None, mode: Optional[str] = None) -> Dict[str, Any]:
        rcfg = self.cfg.get("retrieval", {})
        top_k = int(top_k or rcfg.get("top_k_default", 4))
        t0 = time.perf_counter()
        hits = self.searcher.search(question, top_k=top_k, mode=mode)
        t_retr = time.perf_counter()

        min_score = rcfg.get("min_score")
        abstain = not hits or (min_score is not None and self.searcher.dense_top(question) < float(min_score))
        if abstain:
            answer, used = IDK, hits
        else:
            pcfg = self.cfg["prompt"]
            prompt, used = build_prompt(pcfg["template"], pcfg.get("system", ""), question, hits,
                                        int(rcfg.get("max_context_chars", 6500)),
                                        fits=getattr(self.llm, "fits", None))
            answer = self.llm.generate(prompt)
        t_gen = time.perf_counter()
        return {
            "question": question, "answer": answer, "abstained": abstain,
            "mode": mode or self.searcher.default_mode,
            "retrieved": hits, "context_chunks_used": len(used),
            "latency": {"total_s": round(t_gen - t0, 3), "retrieve_s": round(t_retr - t0, 3),
                        "generate_s": round(t_gen - t_retr, 3)},
        }


_ENGINES: Dict[Tuple[str, str, str], RAGEngine] = {}


def answer_question(question: str, config_path: str = "config/config.yaml", index_dir: str = "data/index",
                    processed_chunks_path: str = "data/processed/chunks.jsonl", top_k: int = 4,
                    mode: Optional[str] = None) -> Dict[str, Any]:
    """Backwards-compatible wrapper; engines are cached so models load only once."""
    key = (config_path, index_dir, processed_chunks_path)
    if key not in _ENGINES:
        _ENGINES[key] = RAGEngine(config_path, index_dir, processed_chunks_path)
    return _ENGINES[key].answer(question, top_k=top_k, mode=mode)

import os
from functools import lru_cache
from typing import Literal, Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field

from rag_pipeline.rag import RAGEngine

app = FastAPI(title="Tech Knowledge RAG API")


@lru_cache(maxsize=1)
def get_engine() -> RAGEngine:
    # Paths come from the environment, never from the request body.
    return RAGEngine(
        config_path=os.getenv("RAG_CONFIG", "config/config.yaml"),
        index_dir=os.getenv("RAG_INDEX_DIR", "data/index"),
        chunks_path=os.getenv("RAG_CHUNKS", "data/processed/chunks.jsonl"),
    )


class AskReq(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(4, ge=1, le=20)
    mode: Optional[Literal["dense", "bm25", "hybrid", "rerank"]] = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(req: AskReq):
    return get_engine().answer(req.question, top_k=req.top_k, mode=req.mode)

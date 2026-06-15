"""
API FastAPI - endpoint POST /ask
"""

import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.retrieve import retrieve
from app.generate import generate


app = FastAPI(title="AssistKB Search", version="0.1.0")


class AskRequest(BaseModel):
    question: str
    top_k: int = 5
    threshold: float = 0.45


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    latency_ms: float
    tokens: dict


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="La question ne peut pas être vide.")

    t0 = time.perf_counter()

    chunks, refused = retrieve(req.question, top_k=req.top_k, threshold=req.threshold)
    result = generate(req.question, chunks, refused)

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    return AskResponse(
        answer=result["answer"],
        sources=result["sources"],
        latency_ms=latency_ms,
        tokens=result["tokens"],
    )

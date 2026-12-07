"""FastAPI service. Run: uvicorn ragkit.api:app --port 8000"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .pipeline import RAGPipeline, default_pipeline


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    app = FastAPI(title="grounded-rag-eval", version="0.1.0")
    state: dict[str, RAGPipeline] = {}

    def get_pipeline() -> RAGPipeline:
        if "p" not in state:
            state["p"] = pipeline or default_pipeline()
        return state["p"]

    @app.get("/health")
    def health() -> dict:
        p = get_pipeline()
        return {
            "status": "ok",
            "retriever": p.retriever.name,
            "generator": p.generator.name,
            "min_evidence": p.min_evidence,
        }

    @app.post("/ask")
    def ask(req: AskRequest) -> dict:
        try:
            return get_pipeline().ask(req.question).to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app


app = create_app()

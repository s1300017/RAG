import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import CrossEncoder

app = FastAPI()

# Load cross‑encoder model once at startup
model_name = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
model = CrossEncoder(model_name)

class RerankRequest(BaseModel):
    query: str
    documents: list[str]
    top_k: int = 5

class RerankResponse(BaseModel):
    scores: list[float]
    ranked_documents: list[str]

@app.post("/rerank", response_model=RerankResponse)
def rerank(request: RerankRequest):
    if not request.documents:
        raise HTTPException(status_code=400, detail="No documents provided")
    # Prepare pairs of (query, document) for scoring
    pairs = [(request.query, doc) for doc in request.documents]
    scores = model.predict(pairs)
    # Sort documents by score descending
    sorted_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    ranked_docs = [request.documents[i] for i in sorted_idx][: request.top_k]
    ranked_scores = [scores[i] for i in sorted_idx][: request.top_k]
    return RerankResponse(scores=ranked_scores, ranked_documents=ranked_docs)

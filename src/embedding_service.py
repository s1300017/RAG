import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

app = FastAPI()

# Load model once at startup
model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
model = SentenceTransformer(model_name)

class EmbedRequest(BaseModel):
    texts: list[str]

class EmbedResponse(BaseModel):
    embeddings: list[list[float]]

@app.post("/embed", response_model=EmbedResponse)
def embed(request: EmbedRequest):
    if not request.texts:
        raise HTTPException(status_code=400, detail="No texts provided")
    embeddings = model.encode(request.texts, convert_to_numpy=True)
    # Convert to list for JSON serialization
    embeddings_list = embeddings.tolist()
    return EmbedResponse(embeddings=embeddings_list)

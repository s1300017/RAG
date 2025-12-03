import os
import httpx
from typing import List
from pypdf import PdfReader

# Service URLs (can be overridden via env vars)
EMBEDDING_URL = os.getenv("EMBEDDING_URL", "http://localhost:8001/embed")
LLM_URL = os.getenv("LLM_URL", "http://localhost:8002/generate")
RERANK_URL = os.getenv("RERANK_URL", "http://localhost:8003/rerank")
DOC_PARSING_URL = os.getenv("DOC_PARSING_URL", "http://localhost:8004/parse")

# Simple wrapper functions
async def embed_texts(texts: List[str]) -> List[List[float]]:
    async with httpx.AsyncClient() as client:
        resp = await client.post(EMBEDDING_URL, json={"texts": texts})
        resp.raise_for_status()
        return resp.json()["embeddings"]

async def generate_text(prompt: str, max_tokens: int = 256, temperature: float = 0.7) -> str:
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            LLM_URL,
            json={"prompt": prompt, "max_tokens": max_tokens, "temperature": temperature},
        )
        resp.raise_for_status()
        return resp.json()["generated_text"]

async def rerank_documents(query: str, documents: List[str], top_k: int = 5) -> List[str]:
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            RERANK_URL,
            json={"query": query, "documents": documents, "top_k": top_k},
        )
        resp.raise_for_status()
        data = resp.json()
        return data["ranked_documents"]

async def parse_document(file_path: str) -> List[str]:
    # Read file bytes and send to doc parsing service
    ext = os.path.splitext(file_path)[1].lower()
    if ext in [".txt", ".md"]:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
        except UnicodeDecodeError:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        chunks = [p.strip() for p in text.split("\n\n") if p.strip()]
        if not chunks:
            chunks = [line.strip() for line in text.splitlines() if line.strip()]
        return chunks
    if ext == ".pdf":
        reader = PdfReader(file_path)
        pages_text: List[str] = []
        for page in reader.pages:
            try:
                t = page.extract_text() or ""
            except Exception:
                t = ""
            t = t.strip()
            if t:
                pages_text.append(t)
        if not pages_text:
            return []
        full_text = "\n\n".join(pages_text)
        chunks: List[str] = []
        max_chars = 800
        overlap = 200
        start = 0
        length = len(full_text)
        while start < length:
            end = min(start + max_chars, length)
            chunk = full_text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end == length:
                break
            start += max_chars - overlap
        if not chunks:
            chunks = [p.strip() for p in full_text.split("\n\n") if p.strip()]
            if not chunks:
                chunks = [line.strip() for line in full_text.splitlines() if line.strip()]
        return chunks
    async with httpx.AsyncClient(timeout=120.0) as client:
        with open(file_path, "rb") as f:
            files = {"file": (os.path.basename(file_path), f.read())}
        resp = await client.post(DOC_PARSING_URL, files=files)
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            print(f"Error response from doc parsing: {resp.text}")
            raise e
        return resp.json()["chunks"]

import psycopg2
from pgvector.psycopg2 import register_vector

# DB config
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5433")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASS = os.getenv("DB_PASS", "postgres")
DB_NAME = os.getenv("DB_NAME", "postgres")

def get_db_connection():
    conn = psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        user=DB_USER,
        password=DB_PASS,
        dbname=DB_NAME
    )
    return conn

def init_db():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id SERIAL PRIMARY KEY,
            content TEXT,
            embedding vector(384)
        )
    """)
    conn.commit()
    cur.close()
    conn.close()

def save_to_db(chunks: List[str], embeddings: List[List[float]]):
    conn = get_db_connection()
    cur = conn.cursor()
    for chunk, emb in zip(chunks, embeddings):
        cur.execute(
            "INSERT INTO documents (content, embedding) VALUES (%s, %s)",
            (chunk, emb)
        )
    conn.commit()
    cur.close()
    conn.close()

def search_db(query_embedding: List[float], top_k: int = 5) -> List[str]:
    conn = get_db_connection()
    register_vector(conn)
    cur = conn.cursor()
    cur.execute(
        "SELECT content FROM documents ORDER BY embedding <=> %s::vector LIMIT %s",
        (query_embedding, top_k)
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return [row[0] for row in rows]

# High‑level pipeline helpers
async def index_documents(file_paths: List[str]):
    """Parse and store document embeddings in PostgreSQL."""
    init_db()
    for path in file_paths:
        chunks = await parse_document(path)
        if not chunks:
            print(f"No chunks extracted from {path}")
            continue
        embeddings = await embed_texts(chunks)
        save_to_db(chunks, embeddings)
        print(f"Indexed {len(chunks)} chunks from {path}")

async def answer_query(query: str, top_k: int = 3) -> str:
    """Retrieve relevant chunks, rerank them, and generate an answer using the LLM."""
    # 1. Embed query
    try:
        print("[answer_query] Embedding query...")
        query_emb = (await embed_texts([query]))[0]
        print("[answer_query] Embedding OK")
    except Exception as e:
        print(f"[answer_query] embed_texts error: {e}")
        raise

    # 2. Retrieve from DB
    print("[answer_query] Searching DB...")
    retrieved_chunks = search_db(query_emb, top_k=top_k * 2) # Fetch more for reranking
    print(f"[answer_query] Retrieved {len(retrieved_chunks)} chunks from DB")
    
    if not retrieved_chunks:
        return "I couldn't find any relevant information in the documents."
        
    # 3. Rerank
    try:
        print("[answer_query] Reranking documents...")
        relevant = await rerank_documents(query, retrieved_chunks, top_k=top_k)
        print(f"[answer_query] Rerank OK, top_k={len(relevant)}")
    except Exception as e:
        print(f"[answer_query] rerank_documents error: {e}")
        raise
    
    # 4. Build prompt
    context = "\n\n".join(relevant)
    # ELYZA-japanese-Llama-2 系で日本語の具体的な回答を得るためのプロンプト
    # ・コンテキストに基づいて 2〜3 文で具体的に回答
    # ・「コンテキストに基づいて〜」のようなメタな前置きは書かず、いきなり回答から始める
    prompt = (
        "以下はコンテキストと質問です。コンテキストに書かれている内容に基づいて、"
        "質問に対する具体的な日本語の答えを2〜3文で述べてください。\n"
        "制約:\n"
        "- 回答はコンテキストに明示的に書かれている事実のみを使ってください。\n"
        "- コンテキストに書かれていないモデル名・数値・設定・手順などを想像で補わないでください。\n"
        "- コンテキストから分からない点がある場合は、その点は『コンテキストからは分かりません』と述べてください。\n"
        "- 『コンテキストに基づいて回答します』などの前置きや、指示文の言い換えは書かないでください。\n"
        "- 箇条書きではなく、2〜3文の文章として日本語で説明してください。\n\n"
        f"コンテキスト:\n{context}\n\n"
        f"質問: {query}\n\n"
        "回答:"
    )
    
    # 5. Generate
    try:
        print("[answer_query] Calling LLM generate_text...")
        answer = await generate_text(prompt)
        print("[answer_query] LLM generate_text OK")
    except Exception as e:
        print(f"[answer_query] generate_text error: {e}")
        raise

    # Fallback: if the answer is clearly generic or too short, try a different prompt
    normalized = answer.strip()
    if len(normalized) < 20 or "コンテキストに基づいて" in normalized:
        print("[answer_query] Answer looks too generic/short, using fallback summarization prompt...")
        fallback_prompt = (
            "以下はコンテキストと質問です。このコンテキストの内容のうち、質問に関連する部分を"
            "日本語で2〜3文にまとめて説明してください。\n"
            "制約:\n"
            "- 回答はコンテキストに書かれている事実のみを使ってください。\n"
            "- コンテキストに書かれていないモデル名・数値・設定・手順などを想像で補わないでください。\n"
            "- 『コンテキストに基づいて回答します』のような前置きや、指示文の繰り返しは書かないでください。\n"
            "- いきなり回答から書き始め、2〜3文の文章として説明してください。\n\n"
            f"コンテキスト:\n{context}\n\n"
            f"質問: {query}\n\n"
            "回答:"
        )
        try:
            answer = await generate_text(fallback_prompt)
            print("[answer_query] Fallback generate_text OK")
        except Exception as e:
            print(f"[answer_query] Fallback generate_text error: {e}")
            raise
    return {
        "answer": answer,
        "contexts": relevant
    }

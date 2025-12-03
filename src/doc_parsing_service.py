import os
import subprocess
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from pdf2image import convert_from_bytes
import io

app = FastAPI()

# Path to docling-serve Docker container or binary
DOCLING_URL = os.getenv("DOCLING_URL", "http://localhost:8000/parse")

class ParseResponse(BaseModel):
    chunks: list[str]

async def _docling_convert(file_bytes: bytes, filename: str, content_type: str) -> list[str]:
    import httpx
    import asyncio

    base_url = DOCLING_URL.rstrip("/")
    submit_url = base_url + "/v1/convert/file/async"

    files = {"files": (filename, file_bytes, content_type)}

    async with httpx.AsyncClient() as client:
        # 1. Start async conversion
        # Use /v1/convert/file/async
        # DOCLING_URL is now http://docling_serve:5001

        resp = await client.post(submit_url, files=files, timeout=30)
        if resp.status_code != 200:
            try:
                detail = resp.json()
            except Exception:
                detail = resp.text
            raise HTTPException(status_code=resp.status_code, detail=f"Docling submit error: {detail}")

        task_id = resp.json().get("task_id")
        if not task_id:
            raise HTTPException(status_code=500, detail="No task_id returned from Docling")

        # 2. Poll for status
        status_url = base_url + f"/v1/status/poll/{task_id}"
        result_url = base_url + f"/v1/result/{task_id}"

        for _ in range(30):  # Poll for 30 seconds max
            await asyncio.sleep(1)
            resp = await client.get(status_url)
            if resp.status_code != 200:
                continue

            status_data = resp.json()
            status = status_data.get("task_status")

            if status == "success":
                break
            elif status == "failure":
                raise HTTPException(status_code=500, detail=f"Docling task failed: {status_data}")
        else:
            raise HTTPException(status_code=504, detail="Docling task timed out")

        # 3. Get result
        resp = await client.get(result_url)
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail="Failed to get Docling result")

        data = resp.json()
        print(f"Docling response keys: {data.keys()}", flush=True)

    # Docling /v1/convert/file returns a structure like:
    # { "document": { ... "texts": [ ... ] ... } } or similar depending on version.
    # However, based on "simple_export" or standard export, we need to find the text.
    # If the response is the document JSON, we need to extract text.
    # Let's dump the response for debugging if needed, or try to extract 'main-text' or similar.
    # For now, let's assume we can extract all text items.

    # If using /v1/convert/file, it might return the full DoclingDocument JSON.
    # We'll try to extract text from it.
    # A simple heuristic: look for "texts" or recursively get "text" fields.

    # For now, just return the whole JSON as string chunks to see what happens,
    # or better, try to extract 'text' fields from 'body' or 'main-text'.

    chunks: list[str] = []
    if "document" in data:
        # New format?
        doc = data["document"]
        import json

        print(f"Document structure: {json.dumps(doc, default=str)[:1000]}...", flush=True)  # Print first 1000 chars
    else:
        doc = data
        print("Using root as document", flush=True)

    # Recursive text extraction (simplified)
    def extract_text(node):
        texts: list[str] = []
        if isinstance(node, dict):
            if "text" in node and isinstance(node["text"], str):
                t = node["text"].strip()
                if t:
                    texts.append(t)
            for k, v in node.items():
                texts.extend(extract_text(v))
        elif isinstance(node, list):
            for item in node:
                texts.extend(extract_text(item))
        return texts

    chunks = []
    if "document" in data:
        doc = data["document"]
        # Check for md_content
        if isinstance(doc, dict) and "md_content" in doc and doc["md_content"]:
            # Split by double newlines to get paragraphs
            text = doc["md_content"]
            chunks = [p.strip() for p in text.split("\n\n") if p.strip()]
        else:
            # Fallback to recursive extraction
            chunks = extract_text(doc)
    else:
        doc = data
        chunks = extract_text(doc)

    # Deduplicate and filter small chunks
    chunks = [c for c in chunks if len(c) > 10]
    return chunks


async def _docling_ocr_from_pdf_bytes(pdf_bytes: bytes) -> list[str]:
    # Convert PDF pages to images and run Docling OCR per page
    images = convert_from_bytes(pdf_bytes)
    all_chunks: list[str] = []

    for idx, img in enumerate(images, start=1):
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        image_bytes = buf.getvalue()
        page_chunks = await _docling_convert(image_bytes, f"page_{idx}.png", "image/png")
        all_chunks.extend(page_chunks)

    # Deduplicate and filter small chunks
    unique: list[str] = []
    seen: set[str] = set()
    for c in all_chunks:
        if c not in seen and len(c) > 10:
            seen.add(c)
            unique.append(c)
    return unique


@app.post("/parse", response_model=ParseResponse)
async def parse(file: UploadFile = File(...)):
    # Simple proxy to docling-serve; assumes docling-serve is running and accepts multipart file
    try:
        # Docling expects 'files' field (plural)
        # We also need to ensure the filename has an extension so Docling can detect type
        filename = file.filename
        if not filename:
            filename = "document.txt" # fallback

        file_bytes = await file.read()
        content_type = file.content_type or "application/octet-stream"
        ext = os.path.splitext(filename)[1].lower()

        if ext == ".pdf":
            # For PDFs, always use OCR pipeline based on images
            chunks = await _docling_ocr_from_pdf_bytes(file_bytes)
        else:
            chunks = await _docling_convert(file_bytes, filename, content_type)

        return ParseResponse(chunks=chunks)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

import os
import json
import urllib.request
import urllib.error
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gpt-oss:120b-cloud")

class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.7

class GenerateResponse(BaseModel):
    generated_text: str

@app.post("/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest):
    try:
        payload = {
            "model": OLLAMA_MODEL,
            "prompt": request.prompt,
            "stream": False,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens,
            },
        }

        url = f"{OLLAMA_BASE_URL}/api/generate"
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urllib.request.urlopen(req, timeout=120) as resp:
            resp_data = resp.read()

        try:
            obj = json.loads(resp_data.decode("utf-8"))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Invalid JSON from Ollama: {e}")

        text = obj.get("response") or ""
        return GenerateResponse(generated_text=text)
    except urllib.error.URLError as e:
        raise HTTPException(status_code=500, detail=f"Ollama connection error: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ollama error: {str(e)}")

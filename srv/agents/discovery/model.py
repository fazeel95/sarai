import json
import httpx

from srv.config import get_settings

MODEL = "qwen3:4b"


# Prompt local model
async def prompt_model(rules: str, question: str, shape: dict) -> dict:
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": rules},
                     {"role": "user", "content": question}],
        "format": shape,
        "think": False,
        "stream": False,
        "options": {"temperature": 0},
    }

    async with httpx.AsyncClient(timeout=300) as client:
        response = await client.post(f"{get_settings().ollama_url}/api/chat", json=body)
        response.raise_for_status()
        
        return json.loads(response.json()["message"]["content"])
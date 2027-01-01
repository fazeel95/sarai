import argparse
import asyncio
import json
import httpx

from evals.index import COLLECTION
from srv.clients.embeddings import Embedder
from srv.clients.qdrant import qdrant_client
from srv.config import get_settings


# Search for the top rank products
async def search(query: str) -> list[str]:
    settings = get_settings()
    qdrant, embedder = qdrant_client(settings), Embedder(settings)
    vector = await embedder.query(query)
    results = await qdrant.query_points(COLLECTION, query=vector, limit=5, with_payload=True)
    await embedder.close()
    await qdrant.close()

    titles = []
    for pt in results.points:
        titles.append(pt.payload["title"])
    
    return titles


# Instructions for the LLM model
def make_prompt(query: str, titles: list[str]) -> str:
    product_list = ""
    for number, title in enumerate(titles, start=1):
        product_list += f"{number}. {title}\n"

    return (
        "You are a shopping assistant.\n"
        f"The shopper searched for: {query}\n\n"
        f"Products:\n{product_list}\n"
        "Check each product against the search. For each one give its number, "
        "a reason of at most 10 words, and matches: true or false. "
        "Do not copy the title."
    )

# Prompt the LLM model
async def prompt_model(prompt: str) -> dict:
    response_json = {
        "type": "object",
        "properties": {
            "select": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "number": {"type": "integer"},
                        "reason": {"type": "string"},
                        "matches": {"type": "boolean"},
                    },
                    "required": ["number", "reason", "matches"],
                },
            }
        },
        "required": ["select"],
    }

    api_body = {
        "model": "qwen3:4b",
        "prompt": prompt,
        "format": response_json,
        "think": False,
        "stream": False,
        "options": {"temperature": 0},
    }

    async with httpx.AsyncClient(timeout=300) as client:
        response = await client.post(f"{get_settings().ollama_url}/api/generate", json=api_body)
        response.raise_for_status()

        return json.loads(response.json()["response"])


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    args = parser.parse_args()

    titles = await search(args.query)
    response = await prompt_model(make_prompt(args.query, titles))

    results = []
    for select in response["select"]:
        print(select)
        ids = select["number"]
        if select["matches"] and 1 <= ids <= len(titles) and ids not in results and len(results) < 3:
            results.append(ids)
            print(f"- {titles[ids - 1]}\n  {select['reason']}\n")

    if not results:
        print("No matching product found.")


if __name__ == "__main__":
    asyncio.run(main())
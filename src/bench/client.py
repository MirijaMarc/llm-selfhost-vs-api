import asyncio
import time

import httpx

BASE_URL = "http://localhost:8080/v1"

async def send_request(prompt : str) -> str:
    payload = {
        "model": "local",
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 128,
        "temperature": 0,
    }

    async with httpx.AsyncClient(timeout=300) as client:
        start = time.perf_counter()
        response = await client.post(f"{BASE_URL}/chat/completions", json=payload)
        duration = time.perf_counter() - start

    data = response.json()
    text = data["choices"][0]["message"]["content"]
    tokens = data["usage"]["completion_tokens"]

    print(f"Réponse : {text[:100]}...")
    print(f"Durée : {duration:.2f}s")
    print(f"Tokens générés : {tokens}")
    print(f"Vitesse : {tokens / duration:.1f} tokens/s")

asyncio.run(send_request("Explique en 3 phrases ce qu'est un LLM"))
                                     
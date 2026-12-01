from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import asdict, dataclass

import httpx


# ---------------------------------------------------------------------------
# 1. Le "reçu" d'une requête : tout ce qu'on a mesuré
# ---------------------------------------------------------------------------
@dataclass
class RequestResult:
    backend: str                 # ex. "llamacpp-mac-q4"
    prompt_id: str               # pour savoir quel prompt a été envoyé
    ok: bool                     # la requête a-t-elle réussi ?
    ttft_s: float | None         # Time To First Token, en secondes
    total_s: float               # durée totale de la requête
    output_tokens: int           # nombre de tokens générés
    tokens_counted_by: str       # "server" (fiable) ou "chunks" (estimation)
    error: str | None = None

    @property
    def tokens_per_s(self) -> float | None:
        """Vitesse d'écriture une fois le premier token arrivé."""
        if not self.ok or self.ttft_s is None or self.output_tokens < 2:
            return None
        generation_time = self.total_s - self.ttft_s
        if generation_time <= 0:
            return None
        # le premier token est compté dans le TTFT, d'où le -1
        return (self.output_tokens - 1) / generation_time


# ---------------------------------------------------------------------------
# 2. Envoyer une requête et chronométrer
# ---------------------------------------------------------------------------
async def send_request(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    model: str,
    prompt: str,
    backend: str,
    prompt_id: str,
    max_tokens: int = 256,
    api_key: str | None = None,
) -> RequestResult:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,          # réponses déterministes = mesures comparables
        "stream": True,            # on reçoit la réponse token par token
        "stream_options": {"include_usage": True},  # demande le vrai compte de tokens
    }
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    start = time.perf_counter()    # chronomètre haute précision
    ttft: float | None = None
    chunks = 0
    server_tokens: int | None = None

    try:
        async with client.stream(
            "POST", f"{base_url.rstrip('/')}/chat/completions",
            json=payload, headers=headers,
        ) as resp:
            resp.raise_for_status()

            # Le serveur envoie des lignes "data: {...}" (Server-Sent Events)
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break

                event = json.loads(data)

                # Dernier message : le serveur donne le vrai nombre de tokens
                usage = event.get("usage")
                if usage and usage.get("completion_tokens") is not None:
                    server_tokens = usage["completion_tokens"]

                # Messages normaux : un morceau de texte
                choices = event.get("choices") or []
                if choices and (choices[0].get("delta") or {}).get("content"):
                    if ttft is None:
                        ttft = time.perf_counter() - start   # premier mot reçu !
                    chunks += 1

        total = time.perf_counter() - start
        return RequestResult(
            backend=backend, prompt_id=prompt_id, ok=True,
            ttft_s=ttft, total_s=total,
            output_tokens=server_tokens if server_tokens is not None else chunks,
            tokens_counted_by="server" if server_tokens is not None else "chunks",
        )

    except Exception as exc:  # une requête ratée ne doit pas planter tout le benchmark
        return RequestResult(
            backend=backend, prompt_id=prompt_id, ok=False,
            ttft_s=None, total_s=time.perf_counter() - start,
            output_tokens=0, tokens_counted_by="none",
            error=f"{type(exc).__name__}: {exc}",
        )


# ---------------------------------------------------------------------------
# 3. Envoyer N requêtes EN MÊME TEMPS (= N utilisateurs simultanés)
# ---------------------------------------------------------------------------
async def send_concurrent(
    *, base_url: str, model: str, prompt: str, backend: str,
    concurrency: int, max_tokens: int = 256, api_key: str | None = None,
) -> tuple[list[RequestResult], float]:
    """Retourne les résultats + la durée totale du lot (pour le débit global)."""
    timeout = httpx.Timeout(600.0)   # un CPU lent peut mettre longtemps
    limits = httpx.Limits(max_connections=concurrency)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        start = time.perf_counter()
        results = await asyncio.gather(*[       # l'équivalent de Promise.all()
            send_request(
                client, base_url=base_url, model=model, prompt=prompt,
                backend=backend, prompt_id=f"p{i}", max_tokens=max_tokens,
                api_key=api_key,
            )
            for i in range(concurrency)
        ])
        wall = time.perf_counter() - start
    return list(results), wall


# ---------------------------------------------------------------------------
# 4. Petit test en ligne de commande
# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Test rapide du client")
    p.add_argument("--base-url", default="http://localhost:8080/v1")
    p.add_argument("--model", default="local")
    p.add_argument("--backend", default="test")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--prompt", default="Explique en 5 phrases ce qu'est un KV cache.")
    args = p.parse_args()

    results, wall = asyncio.run(send_concurrent(
        base_url=args.base_url, model=args.model, prompt=args.prompt,
        backend=args.backend, concurrency=args.concurrency,
        max_tokens=args.max_tokens,
    ))

    for r in results:
        line = asdict(r) | {"tokens_per_s": r.tokens_per_s}
        print(json.dumps(line, ensure_ascii=False))

    total_tokens = sum(r.output_tokens for r in results if r.ok)
    print(f"\n{args.concurrency} requête(s) en {wall:.2f}s "
          f"→ débit global : {total_tokens / wall:.1f} tokens/s")


if __name__ == "__main__":
    main()
"""
Métriques : transformer une liste de reçus (RequestResult) en statistiques.

Une seule requête ne dit pas grand-chose : elle peut être rapide ou lente par
hasard. On regarde donc un lot de requêtes et on calcule :
  - la médiane (p50) : la valeur "typique"
  - le p95 : la valeur sous laquelle se trouvent 95 % des requêtes
            (= ce que vivent les utilisateurs les moins chanceux)
  - le débit global : combien de tokens la machine produit par seconde au total
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from bench.client import RequestResult


# ---------------------------------------------------------------------------
# 1. Calcul d'un percentile
# ---------------------------------------------------------------------------
def percentile(values: list[float], p: float) -> float | None:
    """
    Renvoie la valeur sous laquelle se trouvent p % des valeurs.
    percentile(v, 50) = médiane ; percentile(v, 95) = p95.
    Interpolation linéaire entre les deux valeurs les plus proches.
    """
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]

    position = (len(ordered) - 1) * p / 100   # position "idéale" dans la liste triée
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]

    weight = position - lower                 # à quelle distance on est entre les deux
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


# ---------------------------------------------------------------------------
# 2. Le résumé d'un lot de requêtes
# ---------------------------------------------------------------------------
@dataclass
class BatchSummary:
    backend: str
    concurrency: int
    n_requests: int
    n_ok: int
    error_rate: float                 # entre 0 et 1

    ttft_p50_s: float | None          # attente avant le premier mot
    ttft_p95_s: float | None

    latency_p50_s: float | None       # durée totale d'une requête
    latency_p95_s: float | None

    tokens_per_s_p50: float | None    # vitesse d'écriture vue par UN utilisateur
    tokens_per_s_p95_slowest: float | None  # vitesse des 5 % les plus lents

    total_output_tokens: int
    wall_s: float                     # durée réelle de tout le lot
    throughput_tokens_per_s: float    # débit global de la machine
    requests_per_s: float


def summarize(results: list[RequestResult], wall_s: float, concurrency: int) -> BatchSummary:
    if not results:
        raise ValueError("Aucun résultat à résumer")

    ok = [r for r in results if r.ok]

    ttfts = [r.ttft_s for r in ok if r.ttft_s is not None]
    latencies = [r.total_s for r in ok]
    speeds = [r.tokens_per_s for r in ok if r.tokens_per_s is not None]
    total_tokens = sum(r.output_tokens for r in ok)

    return BatchSummary(
        backend=results[0].backend,
        concurrency=concurrency,
        n_requests=len(results),
        n_ok=len(ok),
        error_rate=1 - len(ok) / len(results),

        ttft_p50_s=percentile(ttfts, 50),
        ttft_p95_s=percentile(ttfts, 95),

        latency_p50_s=percentile(latencies, 50),
        latency_p95_s=percentile(latencies, 95),

        tokens_per_s_p50=percentile(speeds, 50),
        # pour une vitesse, "mauvais" = petit : on regarde donc le 5e percentile
        tokens_per_s_p95_slowest=percentile(speeds, 5),

        total_output_tokens=total_tokens,
        wall_s=wall_s,
        throughput_tokens_per_s=total_tokens / wall_s if wall_s > 0 else 0.0,
        requests_per_s=len(ok) / wall_s if wall_s > 0 else 0.0,
    )


# ---------------------------------------------------------------------------
# 3. Affichage lisible dans le terminal
# ---------------------------------------------------------------------------
def _fmt(value: float | None, unit: str = "", digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}{unit}"


def format_summary(s: BatchSummary) -> str:
    return "\n".join([
        f"Backend : {s.backend} | concurrence : {s.concurrency}",
        f"Requêtes : {s.n_ok}/{s.n_requests} réussies "
        f"(erreurs : {s.error_rate:.0%})",
        f"TTFT            p50 {_fmt(s.ttft_p50_s, 's')}   p95 {_fmt(s.ttft_p95_s, 's')}",
        f"Latence totale  p50 {_fmt(s.latency_p50_s, 's')}   p95 {_fmt(s.latency_p95_s, 's')}",
        f"Vitesse/requête p50 {_fmt(s.tokens_per_s_p50, ' tok/s', 1)}   "
        f"5 % les plus lentes {_fmt(s.tokens_per_s_p95_slowest, ' tok/s', 1)}",
        f"Débit global    {s.throughput_tokens_per_s:.1f} tok/s "
        f"({s.total_output_tokens} tokens en {s.wall_s:.2f}s, "
        f"{s.requests_per_s:.2f} req/s)",
    ])


# ---------------------------------------------------------------------------
# 4. Démo avec des résultats inventés (pas besoin de serveur)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    fake = [
        RequestResult("demo", f"p{i}", True, ttft, total, 100, "server")
        for i, (ttft, total) in enumerate([
            (0.20, 2.0), (0.25, 2.1), (0.22, 2.0), (0.30, 2.4),
            (0.21, 2.0), (0.80, 3.5),   # une requête nettement plus lente
        ])
    ] + [RequestResult("demo", "p6", False, None, 0.1, 0, "none", "ConnectError: refus")]

    summary = summarize(fake, wall_s=3.6, concurrency=7)
    print(format_summary(summary))
    print()
    print(asdict(summary))
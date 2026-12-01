"""
Runner : le chef d'orchestre du benchmark.

1. lit la config d'un backend (où envoyer les requêtes)
2. lit la config d'un scénario (combien de requêtes, à quelle concurrence)
3. fait un échauffement (warmup), puis les mesures niveau par niveau
4. enregistre chaque requête dans results/raw/<run_id>.jsonl (jamais modifié)
5. affiche un résumé par niveau de concurrence
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import socket
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

from bench.client import RequestResult, send_concurrent
from bench.metrics import format_summary, summarize

RAW_DIR = Path("results/raw")


# ---------------------------------------------------------------------------
# 1. Lire les fichiers de config
# ---------------------------------------------------------------------------
def load_yaml(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_api_key(backend: dict) -> str | None:
    """La clé n'est jamais écrite dans le YAML : on lit le NOM d'une variable d'env."""
    env_name = backend.get("api_key_env")
    if not env_name:
        return None
    key = os.environ.get(env_name)
    if not key:
        raise SystemExit(f"Variable d'environnement {env_name} manquante")
    return key


# ---------------------------------------------------------------------------
# 2. Infos sur la machine (pour que chaque chiffre soit traçable)
# ---------------------------------------------------------------------------
def system_info() -> dict:
    return {
        "hostname": socket.gethostname(),
        "os": platform.system(),
        "os_version": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
    }


# ---------------------------------------------------------------------------
# 3. Lancer le benchmark
# ---------------------------------------------------------------------------
async def run(backend: dict, scenario: dict, run_id: str, out_path: Path) -> None:
    api_key = get_api_key(backend)
    common = dict(
        base_url=backend["base_url"],
        model=backend["model"],
        prompt=scenario["prompt"],
        backend=backend["name"],
        max_tokens=scenario["max_tokens"],
        api_key=api_key,
    )
    meta = {
        "run_id": run_id,
        "scenario": scenario["name"],
        "backend_config": backend,
        "system": system_info(),
    }

    # Échauffement : la 1re requête est souvent lente (chargement du modèle,
    # mise en cache...). On la fait mais on ne la compte pas.
    warmup = scenario.get("warmup_requests", 1)
    if warmup:
        print(f"Échauffement ({warmup} requête(s))...")
        warm_results, _ = await send_concurrent(concurrency=warmup, **common)
        if not any(r.ok for r in warm_results):
            raise SystemExit(f"Le serveur ne répond pas : {warm_results[0].error}")

    rounds = scenario.get("rounds", 3)

    with out_path.open("a", encoding="utf-8") as out:
        for concurrency in scenario["concurrency_levels"]:
            level_results: list[RequestResult] = []
            level_wall = 0.0

            # On répète chaque niveau plusieurs fois pour lisser le hasard
            for round_idx in range(rounds):
                results, wall = await send_concurrent(concurrency=concurrency, **common)
                level_results.extend(results)
                level_wall += wall

                # Enregistrement brut : une ligne JSON par requête
                for r in results:
                    record = {
                        **meta,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "concurrency": concurrency,
                        "round": round_idx,
                        "round_wall_s": wall,
                        **asdict(r),
                        "tokens_per_s": r.tokens_per_s,
                    }
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()   # écrit sur le disque tout de suite (si ça plante, on garde ce qui est fait)

            summary = summarize(level_results, level_wall, concurrency)
            print("\n" + format_summary(summary))


# ---------------------------------------------------------------------------
# 4. Ligne de commande
# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Lance un benchmark sur un backend")
    p.add_argument("--backend", required=True, help="chemin du YAML du backend")
    p.add_argument("--scenario", required=True, help="chemin du YAML du scénario")
    args = p.parse_args()

    backend = load_yaml(args.backend)
    scenario = load_yaml(args.scenario)

    run_id = f"{datetime.now():%Y%m%d-%H%M%S}_{backend['name']}_{scenario['name']}"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / f"{run_id}.jsonl"

    print(f"Run {run_id}")
    asyncio.run(run(backend, scenario, run_id, out_path))
    print(f"\nRésultats bruts : {out_path}")


if __name__ == "__main__":
    main()
"""
Calcul des métriques de qualité du pipeline RAG.
Usage : python -m app.metrics
"""

import json
import statistics
import time
from pathlib import Path


def compute_metrics(results: list[dict]) -> dict:
    """
    Calcule les métriques à partir d'une liste de résultats /ask.
    Chaque résultat doit contenir : latency_ms, tokens, refused, top_scores.
    """
    if not results:
        return {}

    latencies = [r["latency_ms"] for r in results]
    refused = [r for r in results if r.get("refused", False)]
    scores = []
    for r in results:
        scores.extend(r.get("top_scores", []))

    prompt_tokens = sum(r.get("tokens", {}).get("prompt", 0) for r in results)
    completion_tokens = sum(r.get("tokens", {}).get("completion", 0) for r in results)
    total_tokens = prompt_tokens + completion_tokens

    # coût projeté Groq llama-3.1-8b (tarif public : ~$0.05/1M tokens)
    cost_per_million = 0.05
    projected_cost = (total_tokens / 1_000_000) * cost_per_million

    metrics = {
        "nb_questions": len(results),
        "taux_refus": round(len(refused) / len(results) * 100, 1),
        "score_moyen_top1": round(statistics.mean(scores), 4) if scores else 0,
        "latence_p50_ms": round(statistics.median(latencies), 1),
        "latence_p95_ms": round(_percentile(latencies, 95), 1),
        "tokens_total": total_tokens,
        "cout_projete_usd": round(projected_cost, 6),
    }
    return metrics


def _percentile(data: list[float], p: int) -> float:
    if not data:
        return 0.0
    sorted_data = sorted(data)
    idx = int(len(sorted_data) * p / 100)
    return sorted_data[min(idx, len(sorted_data) - 1)]


def print_metrics(metrics: dict):
    print("\n" + "=" * 45)
    print("  MÉTRIQUES PIPELINE RAG - AssistKB")
    print("=" * 45)
    for k, v in metrics.items():
        label = k.replace("_", " ").ljust(28)
        print(f"  {label} {v}")
    print("=" * 45 + "\n")


if __name__ == "__main__":
    # exemple avec données fictives pour démo
    sample = [
        {"latency_ms": 450, "refused": False, "top_scores": [0.72, 0.65, 0.58], "tokens": {"prompt": 312, "completion": 87}},
        {"latency_ms": 890, "refused": False, "top_scores": [0.81, 0.74, 0.61], "tokens": {"prompt": 290, "completion": 102}},
        {"latency_ms": 120, "refused": True,  "top_scores": [0.31],             "tokens": {"prompt": 0,   "completion": 0}},
        {"latency_ms": 670, "refused": False, "top_scores": [0.69, 0.63],       "tokens": {"prompt": 275, "completion": 95}},
        {"latency_ms": 200, "refused": True,  "top_scores": [0.28],             "tokens": {"prompt": 0,   "completion": 0}},
    ]
    m = compute_metrics(sample)
    print_metrics(m)

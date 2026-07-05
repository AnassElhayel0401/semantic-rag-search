"""
Évaluation du moteur de recherche sémantique : recall@k et MRR.

Métriques standard en Information Retrieval (IR) :

  recall@k  : proportion des documents pertinents retrouvés dans le top-k.
              Recall@k = |Relevant ∩ Top-k| / |Relevant|

  MRR       : Mean Reciprocal Rank — mesure la position du premier résultat pertinent.
              MRR = (1/|Q|) * Σ 1/rank_i   où rank_i = rang du 1er pertinent pour la requête i.

Les requêtes de test sont construites automatiquement à partir du corpus :
  - Pour chaque requête, on connaît les documents pertinents par catégorie.
  - On vérifie que le moteur retrouve des documents de la bonne catégorie dans le top-k.
"""

from __future__ import annotations

import json
import random
from typing import Callable

import numpy as np


# ------------------------------------------------------------------
# Construction des requêtes de test
# ------------------------------------------------------------------

CATEGORY_QUERIES = {
    "electronics": [
        "microcontroller with I2C interface low power",
        "temperature sensor industrial grade IP67",
        "DC-DC converter SMD voltage regulator",
        "current sensor Hall effect 5V",
        "RF transceiver module embedded systems",
    ],
    "mechanical": [
        "stainless steel bearing high speed rotation",
        "pneumatic cylinder IP65 industrial stroke",
        "ball screw precision assembly linear motion",
        "gear reducer servo motor torque limiter",
        "solenoid valve 6 bar pneumatic control",
    ],
    "chemicals": [
        "industrial degreaser biodegradable halogen-free",
        "epoxy adhesive high temperature resistance",
        "hydraulic fluid viscosity lubrication",
        "conformal coating PCB protection",
        "corrosion inhibitor metal surface treatment",
    ],
    "packaging": [
        "antistatic bubble wrap ESD protection electronics",
        "corrugated cardboard box heavy load pallet",
        "moisture barrier bag desiccant vacuum seal",
        "stretch film pallet wrap logistics warehouse",
        "biodegradable packaging recyclable material",
    ],
    "textiles": [
        "flame retardant workwear safety EN ISO",
        "cut resistant glove ANSI level protection",
        "chemical resistant coverall cleanroom suit",
        "safety harness webbing tensile strength",
        "acoustic damping blanket insulation industrial",
    ],
    "metals": [
        "stainless steel tube mill certificate 316L",
        "aluminum extrusion profile precision tolerance",
        "titanium fastener high strength lightweight",
        "copper busbar conductivity electrical",
        "tool steel plate hardened ground surface",
    ],
    "plastics": [
        "PEEK machined part high temperature chemical resistance",
        "PTFE rod stock low friction coefficient FDA",
        "polycarbonate sheet UV stabilized outdoor",
        "nylon gear blank glass filled polyamide",
        "UHMW-PE wear strip conveyor abrasion",
    ],
    "tools": [
        "torque wrench calibrated NIST traceable",
        "digital caliper micrometer precision measurement",
        "thermal imaging camera inspection maintenance",
        "ultrasonic thickness gauge NDT inspection",
        "oscilloscope 4-channel signal analysis",
    ],
}


def build_test_queries(corpus: list[dict]) -> list[dict]:
    """
    Construit des requêtes de test avec leur liste de documents pertinents.

    Retourne
    --------
    list[dict] : [{query, relevant_ids, category}, ...]
    """
    # Grouper les documents par catégorie
    cat_docs: dict[str, list[dict]] = {}
    for doc in corpus:
        cat = doc["category"]
        cat_docs.setdefault(cat, []).append(doc)

    test_queries = []
    for category, queries in CATEGORY_QUERIES.items():
        relevant_ids = {doc["id"] for doc in cat_docs.get(category, [])}
        for q in queries:
            test_queries.append({
                "query": q,
                "relevant_ids": relevant_ids,
                "category": category,
            })

    random.shuffle(test_queries)
    return test_queries


# ------------------------------------------------------------------
# Calcul des métriques
# ------------------------------------------------------------------

def recall_at_k(
    retrieved_ids: list[int],
    relevant_ids: set[int],
    k: int,
) -> float:
    """
    recall@k = |{retrieved[:k]} ∩ relevant| / min(k, |relevant|)
    Normalisé par min(k, |relevant|) pour éviter recall > 1.
    """
    top_k = set(retrieved_ids[:k])
    n_relevant = min(k, len(relevant_ids))
    if n_relevant == 0:
        return 0.0
    return len(top_k & relevant_ids) / n_relevant


def reciprocal_rank(retrieved_ids: list[int], relevant_ids: set[int]) -> float:
    """1 / rang du 1er document pertinent (0 si aucun)."""
    for rank, doc_id in enumerate(retrieved_ids, 1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


# ------------------------------------------------------------------
# Évaluation complète
# ------------------------------------------------------------------

def evaluate(
    search_fn: Callable[[str, int], list[dict]],
    test_queries: list[dict],
    k_values: list[int] | None = None,
) -> dict:
    """
    Évalue le moteur de recherche sur un ensemble de requêtes de test.

    Paramètres
    ----------
    search_fn : callable(query, k) → list[dict]
        Fonction de recherche (SemanticSearchEngine.search).
    test_queries : list[dict]
        Requêtes de test (sortie de build_test_queries).
    k_values : list[int]
        Valeurs de k à évaluer (défaut : [1, 3, 5, 10]).

    Retourne
    --------
    dict : métriques par valeur de k + MRR global.
    """
    if k_values is None:
        k_values = [1, 3, 5, 10]

    max_k = max(k_values)
    recalls: dict[int, list[float]] = {k: [] for k in k_values}
    rr_scores: list[float] = []

    for tq in test_queries:
        docs = search_fn(tq["query"], max_k)
        retrieved_ids = [d["id"] for d in docs]
        relevant_ids = tq["relevant_ids"]

        rr_scores.append(reciprocal_rank(retrieved_ids, relevant_ids))
        for k in k_values:
            recalls[k].append(recall_at_k(retrieved_ids, relevant_ids, k))

    results = {
        "n_queries": len(test_queries),
        "MRR": round(float(np.mean(rr_scores)), 4),
        "recall@k": {k: round(float(np.mean(recalls[k])), 4) for k in k_values},
    }

    return results


def print_report(results: dict) -> None:
    sep = "=" * 52
    print(f"\n{sep}")
    print("  EVALUATION REPORT - Semantic Search Engine")
    print(sep)
    print(f"  Queries evaluated : {results['n_queries']}")
    print(f"  MRR               : {results['MRR']:.4f}")
    for k, v in results["recall@k"].items():
        bar = "█" * int(v * 20)
        print(f"  Recall@{k:<2}          : {v:.4f}  {bar}")
    print(sep)

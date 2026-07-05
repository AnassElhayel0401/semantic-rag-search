"""
Demo complete: Semantic Search + RAG + Entity Matching pipeline.

Usage:
    python demo.py              # full demo
    python demo.py --build      # force FAISS index rebuild
    python demo.py --eval       # compute recall@k and MRR
    python demo.py --entities   # entity reconciliation demo only
"""

import argparse
import json
import sys
import io
from pathlib import Path

# Force UTF-8 output on Windows
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Assurer que le dossier racine est dans le path
sys.path.insert(0, str(Path(__file__).parent))

from generate_corpus import generate_corpus
from src.embedder import SemanticSearchEngine
from src.entity_matcher import EntityMatcher
from src.evaluation import build_test_queries, evaluate, print_report
from src.rag_pipeline import RAGPipeline

# ── Chemins ────────────────────────────────────────────────────────
CORPUS_PATH = Path("data/catalog.json")
INDEX_PATH = Path("index/faiss_store")

# ── Requêtes de démonstration ──────────────────────────────────────
DEMO_QUERIES = [
    "microcontroller with low power consumption and I2C interface",
    "stainless steel bearing for high speed rotation",
    "biodegradable industrial degreaser REACH compliant",
    "anti-static packaging for sensitive electronics",
    "torque wrench with NIST traceable calibration",
    "PEEK plastic part for high temperature chemical environment",
    "flame retardant safety workwear EN ISO certified",
    "aluminum precision extrusion profile with tight tolerances",
]

SEP = "-" * 70
SEP_DOUBLE = "=" * 70


def load_or_generate_corpus() -> list[dict]:
    """Charge le corpus existant ou en génère un nouveau."""
    if CORPUS_PATH.exists():
        with open(CORPUS_PATH, encoding="utf-8") as f:
            corpus = json.load(f)
        print(f"[Demo] Corpus chargé : {len(corpus)} entrées depuis {CORPUS_PATH}")
    else:
        print("[Demo] Génération du corpus (~800 descriptions)...")
        corpus = generate_corpus(800)
        CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(CORPUS_PATH, "w", encoding="utf-8") as f:
            json.dump(corpus, f, ensure_ascii=False, indent=2)
        print(f"[Demo] Corpus sauvegardé : {len(corpus)} entrées")
    return corpus


def build_or_load_engine(corpus: list[dict], force_rebuild: bool = False) -> SemanticSearchEngine:
    """Construit l'index FAISS ou le charge depuis le disque."""
    engine = SemanticSearchEngine()
    if not force_rebuild and (INDEX_PATH / "faiss.index").exists():
        engine.load(str(INDEX_PATH))
    else:
        print("[Demo] Construction de l'index FAISS...")
        engine.build_index(corpus, text_field="description")
        engine.save(str(INDEX_PATH))
    return engine


# ── Modules de démo ────────────────────────────────────────────────

def run_semantic_search(engine: SemanticSearchEngine) -> None:
    print(f"\n{SEP_DOUBLE}")
    print("  MODULE 1 — RECHERCHE SÉMANTIQUE (Sentence-BERT + FAISS)")
    print(SEP_DOUBLE)

    for query in DEMO_QUERIES[:4]:
        results = engine.search(query, k=3)
        print(f"\nQuery : \"{query}\"")
        print(SEP)
        for i, doc in enumerate(results, 1):
            print(
                f"  [{i}] {doc['name']:<25} | "
                f"cat={doc['category']:<12} | "
                f"score={doc['cosine_score']:.3f} | "
                f"supplier={doc['supplier']}"
            )


def run_rag(engine: SemanticSearchEngine) -> None:
    print(f"\n{SEP_DOUBLE}")
    print("  MODULE 2 — PIPELINE RAG (Retrieval-Augmented Generation)")
    print(SEP_DOUBLE)

    rag = RAGPipeline(engine, k=4)

    rag_queries = [
        "I need a temperature sensor for an industrial monitoring system operating at -40°C",
        "What packaging options are available for electrostatic-sensitive components?",
    ]
    for q in rag_queries:
        rag.query(q, verbose=True)


def run_entity_matching(corpus: list[dict]) -> None:
    print(f"\n{SEP_DOUBLE}")
    print("  MODULE 3 — RÉCONCILIATION D'ENTITÉS (Fuzzy + Cosine)")
    print(SEP_DOUBLE)

    # Extraire tous les noms de fournisseurs du corpus
    all_suppliers = list({doc["supplier"] for doc in corpus})
    print(f"\n[EntityMatcher] {len(all_suppliers)} noms uniques dans le corpus")

    matcher = EntityMatcher(fuzzy_threshold=82.0, cosine_threshold=0.88)
    clusters = matcher.find_clusters(all_suppliers)

    # Afficher uniquement les clusters multi-variants
    multi = {k: v for k, v in clusters.items() if len(v) > 1}
    print(f"\nClusters d'entités équivalentes détectés : {len(multi)}\n")
    for canonical, variants in sorted(multi.items(), key=lambda x: -len(x[1])):
        print(f"  [=] Canonical entity: \"{canonical}\"")
        for v in variants:
            if v != canonical:
                print(f"       ~ \"{v}\"")
    print(f"\nRésultat : {len(all_suppliers)} noms → {len(clusters)} entités distinctes")
    print(f"Réduction : {len(all_suppliers) - len(clusters)} doublons éliminés")


def run_evaluation(engine: SemanticSearchEngine, corpus: list[dict]) -> None:
    print(f"\n{SEP_DOUBLE}")
    print("  MODULE 4 — ÉVALUATION (Recall@k & MRR)")
    print(SEP_DOUBLE)

    test_queries = build_test_queries(corpus)
    print(f"\n[Eval] {len(test_queries)} requêtes de test générées")
    print("[Eval] Évaluation en cours...")

    results = evaluate(engine.search, test_queries, k_values=[1, 3, 5, 10])
    print_report(results)


# ── Point d'entrée ─────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Demo NLP: Semantic Search + RAG + Entity Matching")
    parser.add_argument("--build", action="store_true", help="Force la reconstruction de l'index FAISS")
    parser.add_argument("--eval", action="store_true", help="Évalue recall@k et MRR")
    parser.add_argument("--entities", action="store_true", help="Demo réconciliation d'entités uniquement")
    parser.add_argument("--all", action="store_true", help="Lance tous les modules")
    args = parser.parse_args()

    print(SEP_DOUBLE)
    print("  Semantic Search + RAG + Entity Matching Pipeline")
    print("  Sentence-BERT (MiniLM-L6-v2) | FAISS | LangChain | RapidFuzz")
    print(SEP_DOUBLE)

    corpus = load_or_generate_corpus()
    engine = build_or_load_engine(corpus, force_rebuild=args.build)

    if args.entities:
        run_entity_matching(corpus)
        return

    run_semantic_search(engine)
    run_rag(engine)
    run_entity_matching(corpus)

    if args.eval or args.all:
        run_evaluation(engine, corpus)
    else:
        print(f"\n[Tip] Lancez `python demo.py --eval` pour calculer recall@k et MRR")

    print(f"\n{SEP_DOUBLE}")
    print("  Pipeline terminé avec succès.")
    print(SEP_DOUBLE)


if __name__ == "__main__":
    main()

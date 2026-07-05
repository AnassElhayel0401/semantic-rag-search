"""
Réconciliation d'entités : fuzzy matching (Levenshtein) + similarité cosinus.

Problème : un même fournisseur peut apparaître sous plusieurs formes textuelles :
    "Schneider Electric SA", "Schneider Electric", "Schneider Elec.", "SCHNEIDER ELECTRIC SA"

Approche :
  1. Fuzzy string matching (token_sort_ratio de RapidFuzz) pour capturer les variantes
     typographiques : casse, abréviations, ordre des mots.
  2. Seuil cosinus sur les embeddings Sentence-BERT pour les cas ambigus.
  3. Union-Find pour former les clusters d'entités équivalentes.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from rapidfuzz import fuzz, process
from sentence_transformers import SentenceTransformer


class EntityMatcher:
    """
    Détecte et regroupe les noms d'entités équivalents.

    Paramètres
    ----------
    model_name : str
        Modèle Sentence-BERT pour le calcul des embeddings (option cosinus).
    fuzzy_threshold : float
        Score RapidFuzz minimum (0-100) pour déclarer deux noms équivalents.
    cosine_threshold : float
        Seuil de similarité cosinus pour les cas borderline.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        fuzzy_threshold: float = 82.0,
        cosine_threshold: float = 0.88,
    ) -> None:
        self.fuzzy_threshold = fuzzy_threshold
        self.cosine_threshold = cosine_threshold
        print("[EntityMatcher] Chargement du modèle Sentence-BERT...")
        self.model = SentenceTransformer(model_name)

    # ------------------------------------------------------------------
    # API principale
    # ------------------------------------------------------------------

    def find_clusters(self, names: list[str]) -> dict[str, list[str]]:
        """
        Regroupe les noms d'entités similaires en clusters.

        Paramètres
        ----------
        names : list[str]
            Liste de noms bruts (potentiellement redondants).

        Retourne
        --------
        dict : {représentant → [liste de noms du cluster]}
        """
        unique = list(dict.fromkeys(n.strip() for n in names))
        parent = {n: n for n in unique}

        embeddings = self._encode(unique)

        # Paire (i, j) : fuzzy match + cosine check
        for i in range(len(unique)):
            for j in range(i + 1, len(unique)):
                if self._are_equivalent(unique[i], unique[j], embeddings[i], embeddings[j]):
                    self._union(parent, unique[i], unique[j])

        # Construire les clusters
        clusters: dict[str, list[str]] = defaultdict(list)
        for name in unique:
            root = self._find(parent, name)
            clusters[root].append(name)

        return dict(clusters)

    def normalize(self, name: str, known_names: list[str]) -> str:
        """
        Normalise `name` vers la forme canonique la plus proche dans `known_names`.

        Paramètres
        ----------
        name : str
            Nom à normaliser.
        known_names : list[str]
            Référentiel de noms canoniques.

        Retourne
        --------
        str : nom canonique le plus proche (ou `name` si aucun match > seuil).
        """
        result = process.extractOne(
            name, known_names, scorer=fuzz.token_sort_ratio
        )
        if result and result[1] >= self.fuzzy_threshold:
            return result[0]
        return name

    # ------------------------------------------------------------------
    # Méthodes internes
    # ------------------------------------------------------------------

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def _are_equivalent(
        self, a: str, b: str, emb_a: np.ndarray, emb_b: np.ndarray
    ) -> bool:
        """
        Deux étapes :
          1. Fuzzy score (token_sort_ratio) ≥ fuzzy_threshold → candidat match
          2. Cosine similarity ≥ cosine_threshold → confirmé match
        """
        fuzzy_score = fuzz.token_sort_ratio(a, b)
        if fuzzy_score < self.fuzzy_threshold:
            return False
        cosine = float(np.dot(emb_a, emb_b))
        return cosine >= self.cosine_threshold

    @staticmethod
    def _find(parent: dict, x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path compression
            x = parent[x]
        return x

    @staticmethod
    def _union(parent: dict, a: str, b: str) -> None:
        ra, rb = EntityMatcher._find(parent, a), EntityMatcher._find(parent, b)
        if ra != rb:
            parent[rb] = ra


# ------------------------------------------------------------------
# Demo autonome
# ------------------------------------------------------------------

if __name__ == "__main__":
    test_names = [
        "Schneider Electric SA", "Schneider Electric", "Schneider Elec.",
        "SCHNEIDER ELECTRIC SA",
        "Siemens AG", "Siemens", "Siemens GmbH",
        "ABB Ltd", "ABB", "ABB Group",
        "Legrand SA",
        "Bosch Rexroth", "Bosch Rexroth AG", "BOSCH REXROTH",
    ]

    matcher = EntityMatcher()
    clusters = matcher.find_clusters(test_names)

    print("\n=== Entity clusters detected ===")
    for canonical, variants in clusters.items():
        if len(variants) > 1:
            print(f"  [{canonical}]")
            for v in variants:
                marker = "[=]" if v == canonical else " ~"
                print(f"    {marker} {v}")
        else:
            print(f"  [{canonical}] (unique)")

    print(f"\nTotal : {len(test_names)} noms → {len(clusters)} entités distinctes")

"""
Moteur de recherche sémantique basé sur Sentence-BERT (MiniLM-L6-v2) et FAISS.

Pipeline :
  1. Encoder les descriptions avec SentenceTransformer → vecteurs L2-normalisés
  2. Indexer dans FAISS IndexFlatIP (produit interne = cosine sur vecteurs normalisés)
  3. Requêter par similarité cosinus en temps réel
"""

from __future__ import annotations

import pickle
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class SemanticSearchEngine:
    """
    Moteur de recherche sémantique (Sentence-BERT + FAISS).

    Paramètres
    ----------
    model_name : str
        Identifiant du modèle Sentence-BERT sur Hugging Face Hub.
        Défaut : 'all-MiniLM-L6-v2' (~22 Mo, rapide, bonne qualité en anglais).
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        print(f"[Embedder] Chargement du modèle : {model_name}")
        self.model = SentenceTransformer(model_name)
        self.index: faiss.Index | None = None
        self.documents: list[dict] = []
        self.embeddings: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Construction de l'index
    # ------------------------------------------------------------------

    def build_index(self, documents: list[dict], text_field: str = "description") -> np.ndarray:
        """
        Encode les documents et construit l'index FAISS.

        Paramètres
        ----------
        documents : list[dict]
            Liste de documents (chaque dict doit contenir `text_field`).
        text_field : str
            Champ utilisé pour l'encodage.

        Retourne
        --------
        np.ndarray : matrice d'embeddings (n_docs × dim).
        """
        self.documents = documents
        texts = [doc[text_field] for doc in documents]

        print(f"[Embedder] Encodage de {len(texts)} documents (batch=64)...")
        embeddings = self.model.encode(
            texts, show_progress_bar=False, batch_size=64, normalize_embeddings=True
        )
        embeddings = embeddings.astype(np.float32)

        dim = embeddings.shape[1]
        # IndexFlatIP + normalisation L2 = cosine similarity exacte
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        self.embeddings = embeddings

        print(f"[Embedder] Index FAISS construit : {self.index.ntotal} vecteurs, dim={dim}")
        return embeddings

    # ------------------------------------------------------------------
    # Recherche
    # ------------------------------------------------------------------

    def search(self, query: str, k: int = 5) -> list[dict]:
        """
        Recherche sémantique : retourne les k documents les plus proches.

        Paramètres
        ----------
        query : str
            Texte de la requête.
        k : int
            Nombre de résultats.

        Retourne
        --------
        list[dict] : documents classés par score décroissant (similarité cosinus).
        """
        if self.index is None:
            raise RuntimeError("Index non construit. Appeler build_index() d'abord.")

        q_emb = self.model.encode([query], normalize_embeddings=True).astype(np.float32)
        scores, indices = self.index.search(q_emb, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            doc = dict(self.documents[idx])
            doc["cosine_score"] = round(float(score), 4)
            results.append(doc)
        return results

    def get_embedding(self, text: str) -> np.ndarray:
        """Retourne l'embedding normalisé d'un texte."""
        return self.model.encode([text], normalize_embeddings=True).astype(np.float32)[0]

    # ------------------------------------------------------------------
    # Persistance
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Sauvegarde l'index FAISS et les documents sur disque."""
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(p / "faiss.index"))
        with open(p / "documents.pkl", "wb") as f:
            pickle.dump(self.documents, f)
        print(f"[Embedder] Index sauvegardé dans {p}/")

    def load(self, path: str) -> None:
        """Charge un index FAISS et les documents depuis le disque."""
        p = Path(path)
        self.index = faiss.read_index(str(p / "faiss.index"))
        with open(p / "documents.pkl", "rb") as f:
            self.documents = pickle.load(f)
        print(f"[Embedder] Index chargé : {self.index.ntotal} vecteurs")

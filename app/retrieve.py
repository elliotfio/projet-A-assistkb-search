"""
Retrieval : embedding de la question, recherche Qdrant, seuil de refus.
"""

import os
from sentence_transformers import SentenceTransformer
from app.store import QdrantStore


_model = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def retrieve(query: str, top_k=5, threshold=0.45):
    """
    Recherche les chunks les plus pertinents pour `query`.
    Retourne (results, refused) où refused=True si aucun résultat
    ne dépasse le seuil de similarité.
    """
    model = get_model()
    q_vec = model.encode(query, normalize_embeddings=True).tolist()

    store = QdrantStore()
    raw = store.search(q_vec, top_k=top_k, threshold=0.0)

    if not raw or raw[0].score < threshold:
        return [], True

    results = []
    for hit in raw:
        results.append({
            "score": hit.score,
            "text": hit.payload["text"],
            "source": hit.payload["source"],
            "type": hit.payload.get("type", ""),
            "position": hit.payload.get("position", 0),
        })
    return results, False

"""
Chargement du modèle d'embeddings et indexation du corpus dans Qdrant.
Modèle : all-MiniLM-L6-v2 (384 dim, gratuit, local)
"""

import json
from pathlib import Path
from sentence_transformers import SentenceTransformer

from app.store import QdrantStore


MODEL_NAME = "all-MiniLM-L6-v2"
BATCH_SIZE = 32  # réduit depuis 64, plus stable sur petites machines


def load_model():
    print(f"[embed] chargement du modèle {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    return model


def encode_chunks(chunks: list[dict], model: SentenceTransformer) -> list[list[float]]:
    texts = [c["text"] for c in chunks]
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        batch_vecs = model.encode(batch, normalize_embeddings=True).tolist()
        vectors.extend(batch_vecs)
        print(f"[embed] batch {i // BATCH_SIZE + 1} encodé ({len(batch)} chunks)")
    return vectors


def load_chunks(jsonl_path: str) -> list[dict]:
    chunks = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    print(f"[embed] {len(chunks)} chunks chargés depuis {jsonl_path}")
    return chunks


def run_indexing(chunks_path="corpus/chunks.jsonl"):
    model = load_model()
    chunks = load_chunks(chunks_path)

    store = QdrantStore()
    store.create_collection()

    vectors = encode_chunks(chunks, model)
    store.upsert(chunks, vectors)

    total = store.count()
    print(f"[embed] indexation terminée : {total} points dans Qdrant")


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    run_indexing()

"""
Adaptateur Qdrant : gestion de la collection et opérations CRUD.
"""

import os
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct


QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.getenv("QDRANT_COLLECTION", "assistkb")
VECTOR_DIM = 384


class QdrantStore:
    def __init__(self, url=QDRANT_URL, collection=COLLECTION):
        self.client = QdrantClient(url=url)
        self.collection = collection

    def create_collection(self):
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection in existing:
            print(f"[store] collection '{self.collection}' déjà existante, on garde.")
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )
        print(f"[store] collection '{self.collection}' créée.")

    def upsert(self, chunks: list[dict], vectors: list[list[float]]):
        points = []
        for chunk, vec in zip(chunks, vectors):
            points.append(PointStruct(
                id=chunk["chunk_id"],
                vector=vec,
                payload={
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "type": chunk["type"],
                    "position": chunk["position"],
                },
            ))
        # on insère par batch de 100 pour éviter les timeouts
        batch_size = 100
        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection,
                points=points[i : i + batch_size],
            )
        print(f"[store] {len(points)} points upsertés dans '{self.collection}'")

    def search(self, query_vector: list[float], top_k=5, threshold=0.0):
        # debug : utile pour voir les scores bruts pendant le dev
        print(f"[store] recherche top-{top_k}, threshold={threshold}")
        results = self.client.search(
            collection_name=self.collection,
            query_vector=query_vector,
            limit=top_k,
            score_threshold=threshold,
        )
        return results

    def count(self) -> int:
        info = self.client.get_collection(self.collection)
        return info.points_count

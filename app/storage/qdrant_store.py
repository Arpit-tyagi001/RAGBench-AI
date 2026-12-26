import uuid
import zlib
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence
from qdrant_client import QdrantClient, models

from app.pipeline.tokenizer import tokenize_bm25
from app.schemas.production import HybridSearchHit, MetadataFilter


def text_to_sparse_vector(text: str) -> models.SparseVector:
    tokens = tokenize_bm25(text)
    if not tokens:
        return models.SparseVector(indices=[], values=[])
    counts = Counter(tokens)
    index_weights: Dict[int, float] = {}
    for token, freq in counts.items():
        idx = zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF
        index_weights[idx] = index_weights.get(idx, 0.0) + float(freq)
    indices = list(index_weights.keys())
    values = [index_weights[i] for i in indices]
    return models.SparseVector(indices=indices, values=values)


class QdrantHybridStore:
    def __init__(
        self,
        collection_name: str = "ragbench_chunks",
        vector_size: int = 384,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        client: Optional[QdrantClient] = None,
    ) -> None:
        self.collection_name = collection_name
        self.vector_size = vector_size
        if client is not None:
            self.client = client
        elif url:
            self.client = QdrantClient(url=url, api_key=api_key)
        else:
            self.client = QdrantClient(":memory:")
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection_name):
            return
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )

    def upsert_chunks(
        self,
        chunks: Sequence[Dict[str, Any]],
        dense_vectors: Sequence[Sequence[float]],
    ) -> int:
        if len(chunks) != len(dense_vectors):
            raise ValueError("chunks and dense_vectors must have the same length")
        if not chunks:
            return 0

        points: List[models.PointStruct] = []
        for chunk, dense_vec in zip(chunks, dense_vectors):
            chunk_id = str(chunk["chunk_id"])
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))
            sparse_vec = text_to_sparse_vector(chunk.get("text", ""))
            payload = {
                "chunk_id": chunk_id,
                "doc_id": chunk.get("doc_id", ""),
                "text": chunk.get("text", ""),
                "category": chunk.get("category"),
                "tenant_id": chunk.get("tenant_id"),
            }
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={"dense": list(dense_vec), "sparse": sparse_vec},
                    payload=payload,
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    @staticmethod
    def _build_filter(filters: Optional[MetadataFilter]) -> Optional[models.Filter]:
        if filters is None:
            return None
        conditions: List[models.FieldCondition] = []
        if filters.doc_ids:
            conditions.append(
                models.FieldCondition(
                    key="doc_id",
                    match=models.MatchAny(any=filters.doc_ids),
                )
            )
        if filters.category:
            conditions.append(
                models.FieldCondition(
                    key="category",
                    match=models.MatchValue(value=filters.category),
                )
            )
        if filters.tenant_id:
            conditions.append(
                models.FieldCondition(
                    key="tenant_id",
                    match=models.MatchValue(value=filters.tenant_id),
                )
            )
        return models.Filter(must=conditions) if conditions else None

    def search(
        self,
        query_text: str,
        query_dense_vector: Sequence[float],
        top_k: int = 5,
        filters: Optional[MetadataFilter] = None,
    ) -> List[HybridSearchHit]:
        q_filter = self._build_filter(filters)
        sparse_vec = text_to_sparse_vector(query_text)
        prefetch_limit = max(top_k * 3, 15)

        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=list(query_dense_vector),
                    using="dense",
                    filter=q_filter,
                    limit=prefetch_limit,
                ),
                models.Prefetch(
                    query=sparse_vec,
                    using="sparse",
                    filter=q_filter,
                    limit=prefetch_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )

        hits: List[HybridSearchHit] = []
        for pt in response.points:
            payload = pt.payload or {}
            hits.append(
                HybridSearchHit(
                    chunk_id=str(payload.get("chunk_id", pt.id)),
                    doc_id=str(payload.get("doc_id", "")),
                    text=str(payload.get("text", "")),
                    score=round(float(pt.score), 6),
                    metadata={
                        "category": payload.get("category"),
                        "tenant_id": payload.get("tenant_id"),
                    },
                )
            )
        return hits
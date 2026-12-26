from app.schemas.production import MetadataFilter
from app.storage.qdrant_store import QdrantHybridStore


def test_qdrant_hybrid_upsert_and_prefiltered_search():
    store = QdrantHybridStore(collection_name="test_chunks", vector_size=4)

    chunks = [
        {
            "chunk_id": "c_1",
            "doc_id": "doc_hr",
            "text": "ERR_504_TIMEOUT happens when the gateway times out.",
            "category": "infra",
            "tenant_id": "team_a",
        },
        {
            "chunk_id": "c_2",
            "doc_id": "doc_sec",
            "text": "ERR_504_TIMEOUT is logged in the secret audit trail.",
            "category": "security",
            "tenant_id": "team_b",
        },
    ]
    dense_vecs = [
        [0.9, 0.1, 0.0, 0.0],
        [0.9, 0.1, 0.0, 0.0],
    ]

    inserted = store.upsert_chunks(chunks, dense_vecs)
    assert inserted == 2

    # Pre-filter strictly to tenant_id="team_a"
    hits = store.search(
        query_text="ERR_504_TIMEOUT",
        query_dense_vector=[0.9, 0.1, 0.0, 0.0],
        top_k=5,
        filters=MetadataFilter(tenant_id="team_a"),
    )
    assert len(hits) == 1
    assert hits[0].chunk_id == "c_1"
    assert hits[0].metadata["tenant_id"] == "team_a"


def test_metadata_filter_hash_differs_by_tenant():
    h1 = MetadataFilter(tenant_id="team_a").to_filter_hash()
    h2 = MetadataFilter(tenant_id="team_b").to_filter_hash()
    assert h1 != h2
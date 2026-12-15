from app.controllers.chat_controller import ChatController
from app.controllers.document_controller import DocumentController
from app.core.config import settings
from app.embeddings.embedder import Embedder
from app.generation.llm import LLMClient
from app.repositories.bm25_repository import BM25Repository
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.vector_repository import VectorRepository
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.fusion import get_fusion
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.semantic import SemanticRetriever
from app.services.ingestion_service import IngestionService
from app.services.rag_service import RAGService
from app.services.retrieval_service import RetrievalService

# --- repositories (data) ---
embedder = Embedder(settings.embedding_model)
chunk_repo = ChunkRepository()
vector_repo = VectorRepository(embedder.dim)
bm25_repo = BM25Repository(remove_stopwords=True)

# --- retrieval modules ---
semantic = SemanticRetriever(chunk_repo, vector_repo, embedder)
bm25 = BM25Retriever(chunk_repo, bm25_repo)
fusion = get_fusion(settings.fusion_strategy, settings.rrf_k)
hybrid = HybridRetriever([bm25, semantic], fusion, chunk_repo, settings.candidate_k)

# --- services ---
ingestion_service = IngestionService(chunk_repo, vector_repo, bm25_repo, embedder)
retrieval_service = RetrievalService(
    {"semantic": semantic, "bm25": bm25, "hybrid": hybrid},
    default_mode=settings.retrieval_mode,
)
rag_service = RAGService(retrieval_service, LLMClient())

# --- controllers ---
document_controller = DocumentController(ingestion_service)
chat_controller = ChatController(rag_service)
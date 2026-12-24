from pathlib import Path
from app.pipeline.chunker import TextChunker
from app.pipeline.generator import AnswerGenerator
from app.pipeline.indexer import HybridIndex
from app.pipeline.ingestor import DocumentIngestor
from app.pipeline.reranker import CrossEncoderReranker
from app.pipeline.retriever import HybridRetriever
from app.schemas.contracts import AnswerWithCitations, RetrievedPassage
from app.schemas.manifest import PipelineConfig


class RAGPipeline:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.ingestor = DocumentIngestor()
        self.chunker = TextChunker(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            strategy=config.chunking_strategy,
            parent_chunk_size=config.parent_chunk_size,
        )
        self.index = HybridIndex(embedding_model_name=config.embedding_model)
        self.reranker = (
            CrossEncoderReranker(model_name=config.reranker_model)
            if config.use_reranker
            else None
        )
        self.retriever = HybridRetriever(
            index=self.index,
            retriever_type=config.retriever_type,
            top_k=config.top_k,
            reranker=self.reranker,
            rerank_candidates=config.rerank_candidates,
            expand_parents=(config.chunking_strategy == "parent_child"),
        )
        self.generator = AnswerGenerator(
            model=config.llm_model,
            temperature=config.temperature,
            prompt_version=config.prompt_version,
        )

    def build_and_save_index(self, docs_dir: str | Path, index_dir: str | Path) -> int:
        documents = self.ingestor.load_directory(docs_dir)
        chunks = self.chunker.chunk_documents(documents)
        self.index.build(chunks)
        self.index.save(index_dir)
        return len(chunks)

    def load_index(self, index_dir: str | Path) -> None:
        self.index.load(index_dir)

    def query(self, question: str) -> tuple[list[RetrievedPassage], AnswerWithCitations]:
        passages = self.retriever.retrieve(question)
        answer = self.generator.generate(question, passages)
        return passages, answer


def build_pipeline(config: PipelineConfig) -> RAGPipeline:
    return RAGPipeline(config=config)
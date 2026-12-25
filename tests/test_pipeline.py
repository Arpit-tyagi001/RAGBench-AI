from unittest.mock import patch
import pymupdf
from app.pipeline.chunker import TextChunker
from app.pipeline.generator import AnswerGenerator
from app.pipeline.ingestor import DocumentIngestor, RawDocument
from app.pipeline.tokenizer import tokenize_bm25
from app.schemas.contracts import AnswerWithCitations, Chunk, RetrievedPassage


def test_tokenize_bm25_strips_punctuation_and_keeps_codes():
    tokens = tokenize_bm25("Closed on Sundays. Error E-402!")
    assert tokens == ["closed", "on", "sundays", "error", "e-402"]


def test_ingestor_reads_md_txt_and_pdf(tmp_path):
    (tmp_path / "a.md").write_text("Hello Markdown", encoding="utf-8")
    sub = tmp_path / "nested"
    sub.mkdir()
    (sub / "b.txt").write_text("Hello Text", encoding="utf-8")

    pdf_doc = pymupdf.open()
    page = pdf_doc.new_page()
    page.insert_text((72, 72), "Hello PDF Content")
    pdf_doc.save(str(tmp_path / "c.pdf"))
    pdf_doc.close()

    docs = DocumentIngestor().load_directory(tmp_path)
    by_id = {d.doc_id: d.text for d in docs}
    assert set(by_id.keys()) == {"a", "nested_b", "c"}
    assert "Hello PDF Content" in by_id["c"]


def test_chunker_recursive_spacing_overflow_and_parent_child():
    # Ensure space separator is preserved when merging split lines
    multiline = RawDocument(doc_id="doc1", text="Alpha beta.\nGamma delta.\nEpsilon zeta.")
    chunks = TextChunker(chunk_size=8, chunk_overlap=1, strategy="recursive_token").chunk_documents([multiline])
    joined = " ".join(c.text for c in chunks)
    assert "Alpha beta. Gamma delta." in joined or "Gamma delta. Epsilon zeta." in joined
    assert "beta.Gamma" not in joined and "delta.Epsilon" not in joined

    # Ensure single oversized token block without separators is still split within max_tokens
    long_block = RawDocument(doc_id="doc2", text="word " * 80)
    chunker = TextChunker(chunk_size=25, chunk_overlap=5, strategy="recursive_token")
    split_chunks = chunker.chunk_documents([long_block])
    assert len(split_chunks) > 1
    assert all(chunker.count_tokens(c.text) <= 25 for c in split_chunks)

    # Ensure parent_child attaches parent metadata
    pc_chunks = TextChunker(
        chunk_size=20, chunk_overlap=5, strategy="parent_child", parent_chunk_size=60
    ).chunk_documents([long_block])
    assert len(pc_chunks) > 0
    assert all("parent_id" in c.metadata and "parent_text" in c.metadata for c in pc_chunks)


def test_generator_strips_hallucinated_citations_and_fixes_refusal():
    with patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}):
        gen = AnswerGenerator()

    passage = RetrievedPassage(
        chunk=Chunk(chunk_id="policy_chunk_0", doc_id="policy", text="Office is closed Sunday."),
        score=0.9,
        rank=1,
        retriever_type="hybrid",
    )
    bad = AnswerWithCitations(
        answer="I'm sorry, I do not have that information.",
        cited_chunk_ids=["chunk_id_1"],
        is_refusal=False,
    )
    cleaned = gen._validate_output(bad, [passage])
    assert cleaned.is_refusal is True
    assert cleaned.cited_chunk_ids == []

    # Valid citation is preserved when answering
    good = AnswerWithCitations(
        answer="The office is closed on Sunday.",
        cited_chunk_ids=["policy_chunk_0", "fake_id"],
        is_refusal=False,
    )
    verified = gen._validate_output(good, [passage])
    assert verified.is_refusal is False
    assert verified.cited_chunk_ids == ["policy_chunk_0"]

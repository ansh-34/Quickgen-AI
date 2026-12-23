"""Unit tests for Hybrid RAG sliding-window chunking and BM25 + Dense RRF retrieval."""

import pytest

from src.rag.chunker import SlidingWindowChunker, TextChunk
from src.rag.retriever import HybridRetriever


MULTI_TOPIC_DOCS = [
    (
        "doc_ml",
        "ml_notes.pdf",
        (
            "Backpropagation computes gradients of the loss function with respect to neural network "
            "weights using the chain rule. Stochastic gradient descent updates parameters iteratively "
            "to minimize training error. Batch normalization stabilizes deep hidden activations during training."
        ),
    ),
    (
        "doc_db",
        "dbms_notes.pdf",
        (
            "Third normal form eliminates transitive functional dependencies in relational schemas. "
            "ACID transactions guarantee atomicity, consistency, isolation, and durability across "
            "concurrent database workloads. B-tree indexes accelerate range queries on disk."
        ),
    ),
    (
        "doc_bio",
        "biology_notes.docx",
        (
            "Photosynthesis converts light energy into chemical energy inside chloroplasts using "
            "chlorophyll pigments. The Calvin cycle fixes carbon dioxide into glucose molecules "
            "within the stroma."
        ),
    ),
    (
        "doc_net",
        "networks_notes.txt",
        (
            "Transmission Control Protocol enforces reliable ordered delivery through a three-way "
            "handshake and congestion window control. DNS translates human-readable domain names into "
            "IPv4 or IPv6 addresses."
        ),
    ),
]


def test_sliding_window_chunker_builds_overlapping_chunks():
    """Verifies sentence-boundary chunking and overlap retention across long text."""
    long_text = " ".join(
        f"Sentence number {i} explains concept {i} with sufficient domain words."
        for i in range(1, 28)
    )
    chunker = SlidingWindowChunker(target_words=60, overlap_words=20)
    chunks = chunker.chunk_document(long_text, document_id="docA", document_name="notes.pdf")

    assert len(chunks) >= 3
    assert all(isinstance(c, TextChunk) for c in chunks)
    assert [c.chunk_id for c in chunks] == [f"docA_c{i}" for i in range(len(chunks))]

    # Overlap should repeat trailing sentence(s) from chunk i in chunk i+1
    assert any(s in chunks[1].sentences for s in chunks[0].sentences)


def test_sliding_window_chunker_validates_bounds():
    """Rejects invalid window or overlap parameters."""
    with pytest.raises(ValueError):
        SlidingWindowChunker(target_words=10, overlap_words=2)
    with pytest.raises(ValueError):
        SlidingWindowChunker(target_words=80, overlap_words=80)


def test_hybrid_retriever_bm25_dense_and_rrf_modes():
    """Verifies BM25, Dense (TF-IDF fallback), and Hybrid RRF retrieve matching topics."""
    chunker = SlidingWindowChunker(target_words=100, overlap_words=20)
    chunks = []
    for doc_id, name, text in MULTI_TOPIC_DOCS:
        chunks.extend(chunker.chunk_document(text, document_id=doc_id, document_name=name))

    retriever = HybridRetriever(allow_model_load=False)
    indexed_count = retriever.index_chunks(chunks)
    assert indexed_count == len(chunks)

    for mode in ("bm25", "dense", "hybrid"):
        hits = retriever.retrieve("ACID transactions and relational normal form", top_k=2, mode=mode)
        assert len(hits) == 2
        assert hits[0].chunk.document_id == "doc_db"
        assert hits[0].retrieval_mode == mode
        assert hits[0].score >= hits[1].score

    bio_hits = retriever.retrieve("chloroplasts and Calvin cycle glucose synthesis", top_k=2, mode="hybrid")
    assert bio_hits[0].chunk.document_id == "doc_bio"
    assert bio_hits[0].dense_rank == 1
    assert bio_hits[0].bm25_rank == 1


def test_hybrid_retriever_document_filtering_and_empty_query():
    """Verifies document_ids scoping and graceful fallback on empty queries."""
    chunker = SlidingWindowChunker(target_words=100, overlap_words=20)
    chunks = []
    for doc_id, name, text in MULTI_TOPIC_DOCS:
        chunks.extend(chunker.chunk_document(text, document_id=doc_id, document_name=name))

    retriever = HybridRetriever(allow_model_load=False)
    retriever.index_chunks(chunks)

    filtered = retriever.retrieve("query", top_k=4, document_ids=["doc_net"])
    assert len(filtered) == 1
    assert filtered[0].chunk.document_id == "doc_net"

    empty_q = retriever.retrieve("   ", top_k=2)
    assert len(empty_q) == 2

    with pytest.raises(ValueError):
        retriever.retrieve("acid", top_k=0)

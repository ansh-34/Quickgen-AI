"""Evaluates BM25, Dense (all-MiniLM-L6-v2), and Hybrid RRF retrieval across multi-topic chunks with hard distractors."""

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import OUTPUTS_DIR, get_logger
from src.rag.chunker import SlidingWindowChunker
from src.rag.retriever import HybridRetriever, RetrievalMode

logger = get_logger("RAGBenchmark")

CORPUS_SECTIONS = [
    # Multiple DL chunks (confusable domain)
    (
        "dl_backprop",
        "dl_lecture.pdf",
        "Backpropagation computes gradients of the loss function across network layers using the chain rule. "
        "Vanishing gradients happen when repeated sigmoid derivatives shrink error signals toward zero in deep networks.",
    ),
    (
        "dl_attention",
        "dl_lecture.pdf",
        "Self-attention relates every token in an input sequence to all other tokens using query, key, and value "
        "projections. Multi-head attention captures syntactic and semantic dependencies without recurrent steps.",
    ),
    (
        "dl_lora",
        "dl_lecture.pdf",
        "Low-Rank Adaptation freezes pre-trained transformer weights and injects trainable rank-decomposition matrices "
        "into linear layers, reducing fine-tuning VRAM requirements drastically.",
    ),
    (
        "dl_dropout",
        "dl_lecture.pdf",
        "Dropout randomly zeroes hidden activations during stochastic gradient training to prevent feature "
        "co-adaptation and reduce overfitting on small datasets.",
    ),
    # Multiple DBMS chunks (confusable domain)
    (
        "db_acid",
        "systems_notes.docx",
        "Write-ahead logging and two-phase locking protect atomicity, consistency, isolation, and durability "
        "when power fails mid-transaction or concurrent queries modify shared rows.",
    ),
    (
        "db_norm",
        "systems_notes.docx",
        "Relational normalization removes update anomalies by splitting tables into First, Second, and Third "
        "Normal Form so non-key columns depend solely on the primary key.",
    ),
    (
        "db_btree",
        "systems_notes.docx",
        "B+ tree indexes store sorted keys in balanced disk pages, allowing logarithmic equality lookups and "
        "efficient sequential range scans over millions of table rows.",
    ),
    # Multiple OS & Systems chunks
    (
        "os_deadlock",
        "os_handbook.pdf",
        "Deadlock occurs when four conditions hold simultaneously: mutual exclusion, hold and wait, "
        "no preemption, and circular wait. Banker's algorithm prevents unsafe resource allocation states.",
    ),
    (
        "os_paging",
        "os_handbook.pdf",
        "Virtual memory translates logical addresses into physical RAM frames via multi-level page tables "
        "accelerated by the Translation Lookaside Buffer (TLB).",
    ),
    (
        "sys_resp2",
        "cacheforge_notes.txt",
        "Redis-compatible in-memory stores parse RESP2 bulk strings over non-blocking TCP sockets to serve "
        "sub-millisecond SET, GET, and DEL commands from RAM hash tables.",
    ),
    # Multiple Networking chunks
    (
        "net_tcp",
        "networking.txt",
        "Transmission Control Protocol establishes reliable byte streams via a three-way handshake and adjusts "
        "the congestion window dynamically when packet loss or duplicate acknowledgments occur.",
    ),
    (
        "net_dns",
        "networking.txt",
        "Recursive resolvers query root, top-level domain, and authoritative name servers to map human-readable "
        "hostnames into IPv4 or IPv6 addresses with TTL caching.",
    ),
    # Multiple Science / MLOps chunks
    (
        "bio_photo",
        "biology_notes.docx",
        "Chlorophyll inside plant chloroplasts captures solar photons to split water molecules and release oxygen, "
        "while the Calvin cycle assimilates carbon dioxide into glucose sugars.",
    ),
    (
        "bio_mitosis",
        "biology_notes.docx",
        "Eukaryotic cell division proceeds through prophase, metaphase, anaphase, and telophase so each daughter "
        "nucleus inherits an identical diploid chromosome set.",
    ),
    (
        "chem_thermo",
        "chemistry_notes.txt",
        "Gibbs free energy combines enthalpy and entropy with temperature to determine reaction spontaneity; "
        "catalysts accelerate reaction rates by lowering activation energy barriers.",
    ),
    (
        "ml_quant",
        "mlops_notes.md",
        "Dynamic INT8 quantization converts floating-point linear weights to 8-bit signed integers, cutting "
        "checkpoint RAM footprints by over half while keeping seq2seq accuracy intact.",
    ),
    (
        "nlp_bm25",
        "nlp_notes.md",
        "Okapi BM25 scores sparse lexical term overlap using inverse document frequency and document length "
        "normalization, making it strong for exact acronyms, entity names, and rare identifiers.",
    ),
    (
        "nlp_rrf",
        "nlp_notes.md",
        "Reciprocal Rank Fusion combines ranked candidate lists from disparate retrievers by summing inverse "
        "rank weights without needing score calibration across vector and lexical search.",
    ),
]

# Challenging mix: zero-overlap semantic paraphrases, exact jargon/acronyms, and cross-topic distractors
EVAL_QUERIES = [
    ("why sigmoid derivatives become tiny across many hidden layers", "dl_backprop"),
    ("paralyzed training signals vanishing in deep neural architectures", "dl_backprop"),
    ("connecting every token position in parallel with QKV weights", "dl_attention"),
    ("parameter-efficient fine-tuning by freezing base matrix weights", "dl_lora"),
    ("how small rank-decomposition adapters lower GPU memory cost", "dl_lora"),
    ("randomly silencing neurons during updates to avoid memorization", "dl_dropout"),
    ("crash recovery mechanisms ensuring atomic persistent writes", "db_acid"),
    ("WAL and 2PL preventing dirty reads across concurrent transactions", "db_acid"),
    ("fixing table design so attributes rely strictly on unique identifiers", "db_norm"),
    ("logarithmic disk-backed data structure for fast interval searches", "db_btree"),
    ("processes permanently stuck waiting in a cyclic resource loop", "os_deadlock"),
    ("hardware TLB caching logical-to-physical RAM address lookups", "os_paging"),
    ("RESP2 TCP command protocol", "sys_resp2"),
    ("three-way SYN packet stream reliability and congestion backoff", "net_tcp"),
    ("how recursive name resolution turns URLs into IPv6 locations", "net_dns"),
    ("how green leaves turn sunlight and atmospheric gas into sugar", "bio_photo"),
    ("chromosome separation stages producing two identical daughter cells", "bio_mitosis"),
    ("predicting whether a chemical transformation proceeds spontaneously", "chem_thermo"),
    ("shrinking PyTorch model checkpoint footprint using 8-bit numbers", "ml_quant"),
    ("merging uncalibrated sparse and dense search rankings cleanly", "nlp_rrf"),
]


def run_rag_benchmark() -> Dict[str, Any]:
    """Benchmarks BM25 vs. Dense MiniLM vs. Hybrid RRF retrieval quality and latency."""
    chunker = SlidingWindowChunker(target_words=120, overlap_words=20)
    chunks = []
    for doc_id, fname, text in CORPUS_SECTIONS:
        chunks.extend(chunker.chunk_document(text, document_id=doc_id, document_name=fname))

    retriever = HybridRetriever(allow_model_load=True)
    retriever.index_chunks(chunks)

    modes: List[RetrievalMode] = ["bm25", "dense", "hybrid"]
    summary: Dict[str, Any] = {
        "corpus_chunks": len(chunks),
        "queries_count": len(EVAL_QUERIES),
        "embedding_backend": "sentence-transformers/all-MiniLM-L6-v2"
        if retriever._dense_matrix is not None
        else "tfidf_fallback",
        "modes": {},
    }

    for mode in modes:
        recall_at_1 = 0
        recall_at_3 = 0
        mrr_sum = 0.0
        t0 = time.perf_counter()

        for query, expected_doc_id in EVAL_QUERIES:
            hits = retriever.retrieve(query=query, top_k=5, mode=mode)
            ranked_docs = [h.chunk.document_id for h in hits]
            if ranked_docs and ranked_docs[0] == expected_doc_id:
                recall_at_1 += 1
            if expected_doc_id in ranked_docs[:3]:
                recall_at_3 += 1
            if expected_doc_id in ranked_docs:
                mrr_sum += 1.0 / (ranked_docs.index(expected_doc_id) + 1)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        n_q = len(EVAL_QUERIES)
        summary["modes"][mode] = {
            "recall_at_1_pct": round((recall_at_1 / n_q) * 100.0, 2),
            "recall_at_3_pct": round((recall_at_3 / n_q) * 100.0, 2),
            "mrr_at_5": round(mrr_sum / n_q, 4),
            "mean_query_latency_ms": round(elapsed_ms / n_q, 3),
        }

    out_dir = OUTPUTS_DIR / "rag_evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "rag_benchmark.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig_dir = PROJECT_ROOT / "docs" / "images"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "rag_retrieval_benchmark.png"

    labels = ["BM25 (Sparse)", "MiniLM (Dense)", "Hybrid (BM25 + RRF)"]
    r1 = [summary["modes"][m]["recall_at_1_pct"] for m in modes]
    r3 = [summary["modes"][m]["recall_at_3_pct"] for m in modes]
    mrr = [summary["modes"][m]["mrr_at_5"] * 100.0 for m in modes]

    x = np.arange(len(labels))
    w = 0.24
    plt.figure(figsize=(8.6, 4.7), dpi=180)
    b1 = plt.bar(x - w, r1, width=w, label="Recall@1 (%)", color="#3b82f6")
    b2 = plt.bar(x, r3, width=w, label="Recall@3 (%)", color="#10b981")
    b3 = plt.bar(x + w, mrr, width=w, label="MRR@5 (x100)", color="#8b5cf6")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            plt.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.title(f"Hybrid RAG Retrieval Evaluation ({len(EVAL_QUERIES)} Topic, Acronym & Paraphrase Queries)", fontsize=11.5, fontweight="bold", pad=12)
    plt.xticks(x, labels, fontsize=10)
    plt.ylim(0, 118)
    plt.ylabel("Score (%)", fontsize=10)
    plt.grid(axis="y", linestyle="--", alpha=0.35)
    plt.legend(loc="upper center", ncol=3, fontsize=8.5, frameon=True, facecolor="white")
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()

    logger.info("Saved RAG benchmark JSON to %s and chart to %s", json_path, fig_path)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_rag_benchmark(), indent=2))

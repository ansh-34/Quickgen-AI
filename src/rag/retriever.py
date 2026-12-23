"""Hybrid BM25 + Dense Embedding Retriever with Reciprocal Rank Fusion (RRF)."""

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Any, Dict, List, Literal, Optional, Sequence, Set

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import get_logger
from src.rag.chunker import TextChunk

logger = get_logger("HybridRetriever")

RetrievalMode = Literal["hybrid", "dense", "bm25"]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize_bm25(text: str) -> List[str]:
    return _TOKEN_RE.findall(str(text or "").lower())


@dataclass(frozen=True)
class RetrievedChunk:
    """Ranked retrieval match with component scores and provenance."""

    chunk: TextChunk
    score: float
    dense_score: float
    bm25_score: float
    dense_rank: Optional[int]
    bm25_rank: Optional[int]
    retrieval_mode: RetrievalMode


class _BM25Index:
    """Lightweight Okapi BM25 lexical index over TextChunk documents."""

    def __init__(self, chunks: Sequence[TextChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_tokens: List[List[str]] = [_tokenize_bm25(c.text) for c in chunks]
        self.doc_freqs: List[Counter[str]] = [Counter(tokens) for tokens in self.doc_tokens]
        self.doc_lens: List[int] = [len(tokens) for tokens in self.doc_tokens]
        self.num_docs = len(chunks)
        self.avg_dl = (sum(self.doc_lens) / self.num_docs) if self.num_docs > 0 else 1.0

        df: Counter[str] = Counter()
        for counts in self.doc_freqs:
            for term in counts:
                df[term] += 1

        self.idf: Dict[str, float] = {
            term: math.log((self.num_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> List[float]:
        """Computes Okapi BM25 scores for every indexed chunk."""
        q_tokens = _tokenize_bm25(query)
        if not q_tokens or self.num_docs == 0:
            return [0.0] * self.num_docs

        scores = [0.0] * self.num_docs
        avg_dl = self.avg_dl or 1.0

        for idx in range(self.num_docs):
            tf_map = self.doc_freqs[idx]
            dl = self.doc_lens[idx]
            total = 0.0
            for term in q_tokens:
                if term not in tf_map:
                    continue
                tf = tf_map[term]
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                total += idf * (tf * (self.k1 + 1.0)) / max(denom, 1e-9)
            scores[idx] = total
        return scores


class HybridRetriever:
    """Retrieves relevant chunks via Dense MiniLM vectors, Okapi BM25, or RRF fusion."""

    def __init__(
        self,
        embedding_model: Optional[Any] = None,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        rrf_k: int = 60,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        allow_model_load: bool = True,
    ) -> None:
        self.embedding_model_name = embedding_model_name
        self.rrf_k = rrf_k
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.allow_model_load = allow_model_load
        self._embedding_model = embedding_model
        self._model_load_attempted = embedding_model is not None

        self._chunks: List[TextChunk] = []
        self._bm25: Optional[_BM25Index] = None
        self._dense_matrix: Optional[np.ndarray] = None
        self._tfidf_vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix: Optional[Any] = None

    def _get_embedding_model(self) -> Optional[Any]:
        if self._embedding_model is not None:
            return self._embedding_model
        if self._model_load_attempted or not self.allow_model_load:
            return None
        self._model_load_attempted = True
        try:
            from sentence_transformers import SentenceTransformer

            self._embedding_model = SentenceTransformer(
                self.embedding_model_name,
                local_files_only=True,
            )
            logger.info("Loaded local SentenceTransformer '%s' for RAG.", self.embedding_model_name)
        except Exception as exc:
            logger.warning("SentenceTransformer unavailable for dense RAG (%s); using TF-IDF dense fallback.", exc)
            self._embedding_model = None
        return self._embedding_model

    @staticmethod
    def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return matrix / norms

    def index_chunks(self, chunks: Sequence[TextChunk]) -> int:
        """Builds BM25 and dense vector indices over the provided TextChunk list."""
        self._chunks = list(chunks)
        self._bm25 = _BM25Index(self._chunks, k1=self.bm25_k1, b=self.bm25_b) if self._chunks else None
        self._dense_matrix = None
        self._tfidf_vectorizer = None
        self._tfidf_matrix = None

        if not self._chunks:
            return 0

        texts = [c.text for c in self._chunks]
        emb_model = self._get_embedding_model()
        if emb_model is not None:
            try:
                raw_vecs = emb_model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
                mat = np.asarray(raw_vecs, dtype=np.float32)
                if mat.ndim == 1:
                    mat = mat.reshape(1, -1)
                self._dense_matrix = self._l2_normalize(mat)
                return len(self._chunks)
            except Exception as exc:
                logger.warning("Dense encoding failed (%s); falling back to TF-IDF vectors.", exc)

        self._tfidf_vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        self._tfidf_matrix = self._tfidf_vectorizer.fit_transform(texts)
        return len(self._chunks)

    def _compute_dense_scores(self, query: str) -> List[float]:
        n = len(self._chunks)
        if n == 0 or not query.strip():
            return [0.0] * n

        if self._dense_matrix is not None and self._embedding_model is not None:
            q_vec = self._embedding_model.encode([query], convert_to_numpy=True, show_progress_bar=False)
            q_mat = self._l2_normalize(np.asarray(q_vec, dtype=np.float32).reshape(1, -1))
            sims = (self._dense_matrix @ q_mat.T).reshape(-1)
            return [max(0.0, float(s)) for s in sims]

        if self._tfidf_vectorizer is not None and self._tfidf_matrix is not None:
            q_vec = self._tfidf_vectorizer.transform([query])
            sims = cosine_similarity(self._tfidf_matrix, q_vec).reshape(-1)
            return [max(0.0, float(s)) for s in sims]

        return [0.0] * n

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        document_ids: Optional[Sequence[str]] = None,
    ) -> List[RetrievedChunk]:
        """Retrieves the top_k most relevant chunks for query under the chosen mode."""
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        if not self._chunks:
            return []

        allowed_ids: Optional[Set[str]] = set(document_ids) if document_ids else None
        candidate_indices = [
            i for i, c in enumerate(self._chunks)
            if allowed_ids is None or c.document_id in allowed_ids
        ]
        if not candidate_indices:
            return []

        clean_query = " ".join(str(query or "").split())
        if not clean_query:
            return [
                RetrievedChunk(
                    chunk=self._chunks[i],
                    score=1.0,
                    dense_score=0.0,
                    bm25_score=0.0,
                    dense_rank=None,
                    bm25_rank=None,
                    retrieval_mode=mode,
                )
                for i in candidate_indices[:top_k]
            ]

        bm25_all = self._bm25.score_all(clean_query) if self._bm25 is not None else [0.0] * len(self._chunks)
        dense_all = self._compute_dense_scores(clean_query) if mode in ("hybrid", "dense") else [0.0] * len(self._chunks)

        dense_sorted = sorted(candidate_indices, key=lambda idx: dense_all[idx], reverse=True)
        bm25_sorted = sorted(candidate_indices, key=lambda idx: bm25_all[idx], reverse=True)

        dense_rank_map = {idx: rank + 1 for rank, idx in enumerate(dense_sorted)}
        bm25_rank_map = {idx: rank + 1 for rank, idx in enumerate(bm25_sorted)}

        max_rrf = 2.0 / (self.rrf_k + 1)
        results: List[RetrievedChunk] = []

        for idx in candidate_indices:
            d_score = float(dense_all[idx])
            b_score = float(bm25_all[idx])
            d_rank = dense_rank_map.get(idx)
            b_rank = bm25_rank_map.get(idx)

            if mode == "dense":
                final_score = d_score
            elif mode == "bm25":
                final_score = b_score
            else:
                rrf_raw = (1.0 / (self.rrf_k + d_rank)) + (1.0 / (self.rrf_k + b_rank))
                final_score = rrf_raw / max_rrf

            results.append(
                RetrievedChunk(
                    chunk=self._chunks[idx],
                    score=round(float(final_score), 4),
                    dense_score=round(d_score, 4),
                    bm25_score=round(b_score, 4),
                    dense_rank=d_rank if mode in ("hybrid", "dense") else None,
                    bm25_rank=b_rank if mode in ("hybrid", "bm25") else None,
                    retrieval_mode=mode,
                )
            )

        results.sort(key=lambda item: (item.score, item.dense_score, item.bm25_score), reverse=True)
        return results[:top_k]

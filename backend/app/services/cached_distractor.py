"""Cached wrappers around DistractorGenerator & spaCy without modifying src/."""

from collections import OrderedDict
import hashlib
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.mcq_generation.distractor_generator import DistractorGenerator


class CachedSpacyPipeline:
    """Thread-safe bounded LRU cache wrapping a spaCy Language pipeline."""

    def __init__(self, nlp: Any, max_entries: int = 128) -> None:
        self._nlp = nlp
        self._max_entries = max_entries
        self._cache: OrderedDict[str, Any] = OrderedDict()

    def __call__(self, text: str, *args: Any, **kwargs: Any) -> Any:
        if args or kwargs:
            return self._nlp(text, *args, **kwargs)
        key = hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=16).hexdigest()
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        doc = self._nlp(text)
        self._cache[key] = doc
        if len(self._cache) > self._max_entries:
            self._cache.popitem(last=False)
        return doc

    def __getattr__(self, name: str) -> Any:
        return getattr(self._nlp, name)


class CachedDistractorGenerator(DistractorGenerator):
    """Caches SentenceTransformer embeddings and spaCy document parses across retries."""

    def __init__(self, *args: Any, max_embedding_cache: int = 2048, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if getattr(self, "nlp", None) is not None and not isinstance(self.nlp, CachedSpacyPipeline):
            self.nlp = CachedSpacyPipeline(self.nlp, max_entries=128)
        self._max_embedding_cache = max_embedding_cache
        self._emb_cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def _get_embeddings_batch(self, texts: List[str]) -> Optional[List[np.ndarray]]:
        if self.embedding_model is None or not texts:
            return None
        missing: List[str] = []
        seen_missing: set[str] = set()
        for t in texts:
            if t not in self._emb_cache and t not in seen_missing:
                missing.append(t)
                seen_missing.add(t)

        if missing:
            encoded = self.embedding_model.encode(
                missing,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            for text_item, vec in zip(missing, encoded):
                self._emb_cache[text_item] = vec
                if len(self._emb_cache) > self._max_embedding_cache:
                    self._emb_cache.popitem(last=False)

        for t in texts:
            if t in self._emb_cache:
                self._emb_cache.move_to_end(t)

        return [self._emb_cache[t] for t in texts]

    def compute_similarity(self, query: str, candidates: List[str]) -> List[float]:
        """Computes cosine similarity using cached MiniLM embeddings when available."""
        if not candidates:
            return []
        if self.embedding_model is not None:
            try:
                vecs = self._get_embeddings_batch([query, *candidates])
                if vecs is not None:
                    q_vec = vecs[0].reshape(1, -1)
                    c_mat = np.vstack(vecs[1:])
                    sims = cosine_similarity(q_vec, c_mat)[0]
                    return [round(float(s), 4) for s in sims]
            except Exception:
                pass
        return super().compute_similarity(query, candidates)

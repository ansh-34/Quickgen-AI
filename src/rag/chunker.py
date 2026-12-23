"""Sentence-aware sliding-window chunking with document provenance metadata."""

from dataclasses import dataclass, field
import re
from typing import List, Optional, Sequence, Tuple


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


@dataclass(frozen=True)
class TextChunk:
    """Single retrievable chunk tied back to its source document and position."""

    chunk_id: str
    document_id: str
    document_name: str
    chunk_index: int
    text: str
    word_count: int
    sentences: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.sentences, tuple):
            object.__setattr__(self, "sentences", tuple(self.sentences))


def split_sentences_fallback(text: str) -> List[str]:
    """Splits clean text into sentences when pre-tokenized sentences are not supplied."""
    cleaned = " ".join(str(text or "").split())
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    return parts or [cleaned]


class SlidingWindowChunker:
    """Splits documents along sentence boundaries using overlapping word windows."""

    def __init__(self, target_words: int = 160, overlap_words: int = 40) -> None:
        if target_words < 20:
            raise ValueError(f"target_words must be >= 20, got {target_words}")
        if overlap_words < 0 or overlap_words >= target_words:
            raise ValueError(
                f"overlap_words must be in [0, target_words), got {overlap_words}"
            )
        self.target_words = target_words
        self.overlap_words = overlap_words

    def chunk_document(
        self,
        text: str,
        document_id: str = "doc_0",
        document_name: str = "Study Notes",
        sentences: Optional[Sequence[str]] = None,
    ) -> List[TextChunk]:
        """Builds overlapping sentence-aligned chunks from a single document."""
        sent_list = [
            " ".join(str(s).split())
            for s in (sentences if sentences is not None else split_sentences_fallback(text))
            if str(s).strip()
        ]
        if not sent_list:
            cleaned = " ".join(str(text or "").split())
            if not cleaned:
                return []
            sent_list = [cleaned]

        chunks: List[TextChunk] = []
        start_idx = 0
        chunk_idx = 0
        n = len(sent_list)

        while start_idx < n:
            window_sents: List[str] = []
            window_words = 0
            end_idx = start_idx

            while end_idx < n:
                sent = sent_list[end_idx]
                w_cnt = len(sent.split())
                if window_sents and window_words + w_cnt > self.target_words:
                    break
                window_sents.append(sent)
                window_words += w_cnt
                end_idx += 1

            chunk_text = " ".join(window_sents).strip()
            if chunk_text:
                chunks.append(
                    TextChunk(
                        chunk_id=f"{document_id}_c{chunk_idx}",
                        document_id=document_id,
                        document_name=document_name,
                        chunk_index=chunk_idx,
                        text=chunk_text,
                        word_count=window_words,
                        sentences=tuple(window_sents),
                    )
                )
                chunk_idx += 1

            if end_idx >= n:
                break

            # Step back from end_idx to keep ~overlap_words of shared context
            if self.overlap_words == 0:
                next_start = end_idx
            else:
                acc = 0
                next_start = end_idx
                while next_start > start_idx + 1 and acc < self.overlap_words:
                    next_start -= 1
                    acc += len(sent_list[next_start].split())
                if next_start <= start_idx:
                    next_start = min(start_idx + 1, end_idx)

            start_idx = next_start

        return chunks

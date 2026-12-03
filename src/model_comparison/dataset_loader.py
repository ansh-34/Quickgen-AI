"""Strictly read-only prepared SciQ dataset loader and integrity auditor."""

from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

from src.config import DATASET_SPLITS, PREPARED_DATA_DIR, PROCESSED_DATA_DIR, get_logger
from src.model_comparison.model_config import format_qg_prompt

logger = get_logger("ComparisonDatasetLoader")

REQUIRED_PREPARED_FIELDS: Tuple[str, ...] = (
    "source_text",
    "target_text",
    "context",
    "answer",
    "question",
    "split",
)


def _normalize_text(value: Any) -> str:
    """Collapses whitespace and lowercases text for duplicate/leakage comparison."""
    return " ".join(str(value or "").strip().lower().split())


@dataclass(frozen=True)
class PreparedQARecord:
    """Normalized read-only representation of a single prepared QG example."""

    index: int
    split: str
    context: str
    answer: str
    question: str
    source_text: str
    target_text: str

    def to_dict(self) -> Dict[str, Any]:
        """Serializes record fields cleanly."""
        return asdict(self)


@dataclass(frozen=True)
class SplitStats:
    """Intra-split completeness and duplicate counts for a prepared split."""

    split: str
    file_path: str
    num_rows: int
    empty_context: int
    empty_answer: int
    empty_question: int
    prompt_format_mismatches: int
    duplicate_triplets: int
    duplicate_context_answer: int
    duplicate_questions: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CrossSplitOverlap:
    """Pairwise overlap diagnostics between two dataset splits."""

    split_a: str
    split_b: str
    exact_triplet_overlap: int
    context_answer_overlap: int
    question_text_overlap: int
    context_text_overlap: int
    sample_overlapping_questions: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DatasetIntegrityReport:
    """Full dataset integrity report across train, validation, and test prepared splits."""

    prepared_dir: str
    is_schema_valid: bool
    has_missing_values: bool
    has_cross_split_triplet_overlap: bool
    has_cross_split_context_answer_overlap: bool
    has_cross_split_question_overlap: bool
    split_stats: Dict[str, SplitStats]
    cross_split_overlaps: List[CrossSplitOverlap]
    notes: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prepared_dir": self.prepared_dir,
            "is_schema_valid": self.is_schema_valid,
            "has_missing_values": self.has_missing_values,
            "has_cross_split_triplet_overlap": self.has_cross_split_triplet_overlap,
            "has_cross_split_context_answer_overlap": self.has_cross_split_context_answer_overlap,
            "has_cross_split_question_overlap": self.has_cross_split_question_overlap,
            "split_stats": {k: v.to_dict() for k, v in self.split_stats.items()},
            "cross_split_overlaps": [item.to_dict() for item in self.cross_split_overlaps],
            "notes": list(self.notes),
        }


def _triplet_key(record: PreparedQARecord) -> Tuple[str, str, str]:
    return (
        _normalize_text(record.context),
        _normalize_text(record.answer),
        _normalize_text(record.question),
    )


def _ca_key(record: PreparedQARecord) -> Tuple[str, str]:
    return (_normalize_text(record.context), _normalize_text(record.answer))


class ComparisonDatasetLoader:
    """Loads prepared SciQ splits read-only and verifies integrity before model comparison."""

    def __init__(
        self,
        prepared_dir: Optional[Path] = None,
        processed_dir: Optional[Path] = None,
    ) -> None:
        self.prepared_dir = Path(prepared_dir).resolve() if prepared_dir else PREPARED_DATA_DIR.resolve()
        self.processed_dir = Path(processed_dir).resolve() if processed_dir else PROCESSED_DATA_DIR.resolve()

    def get_split_path(self, split: str) -> Path:
        """Returns the expected JSON file path for a split without creating or editing files."""
        if split not in DATASET_SPLITS:
            raise ValueError(f"Invalid split '{split}'. Expected one of {DATASET_SPLITS}.")
        return self.prepared_dir / f"{split}_prepared.json"

    def load_split(self, split: str) -> List[PreparedQARecord]:
        """Loads one prepared JSON split in deterministic file order and validates required keys."""
        split_path = self.get_split_path(split)
        if not split_path.exists():
            raise FileNotFoundError(
                f"Prepared dataset split file not found: {split_path}. "
                "Existing dataset splits must be prepared prior to comparison."
            )

        raw_records = json.loads(split_path.read_text(encoding="utf-8"))
        if not isinstance(raw_records, list):
            raise ValueError(f"Expected JSON list in {split_path}, got {type(raw_records).__name__}.")

        records: List[PreparedQARecord] = []
        for idx, item in enumerate(raw_records):
            if not isinstance(item, dict):
                raise ValueError(f"Expected object at index {idx} in {split_path}.")
            missing_keys = [field for field in REQUIRED_PREPARED_FIELDS if field not in item]
            if missing_keys:
                raise ValueError(
                    f"Record {idx} in {split_path} is missing required fields: {missing_keys}"
                )
            records.append(
                PreparedQARecord(
                    index=idx,
                    split=str(item["split"]),
                    context=str(item["context"]),
                    answer=str(item["answer"]),
                    question=str(item["question"]),
                    source_text=str(item["source_text"]),
                    target_text=str(item["target_text"]),
                )
            )
        return records

    def load_all_splits(self) -> Dict[str, List[PreparedQARecord]]:
        """Loads train, validation, and test splits strictly read-only."""
        return {split: self.load_split(split) for split in DATASET_SPLITS}

    @staticmethod
    def _compute_split_stats(
        split: str,
        file_path: Path,
        records: Sequence[PreparedQARecord],
    ) -> SplitStats:
        empty_ctx = sum(1 for r in records if not r.context.strip())
        empty_ans = sum(1 for r in records if not r.answer.strip())
        empty_q = sum(1 for r in records if not r.question.strip())
        prompt_mismatches = sum(
            1 for r in records if r.source_text != format_qg_prompt(r.context, r.answer)
        )

        triplet_counts = Counter(_triplet_key(r) for r in records)
        ca_counts = Counter(_ca_key(r) for r in records)
        q_counts = Counter(_normalize_text(r.question) for r in records)

        return SplitStats(
            split=split,
            file_path=str(file_path),
            num_rows=len(records),
            empty_context=empty_ctx,
            empty_answer=empty_ans,
            empty_question=empty_q,
            prompt_format_mismatches=prompt_mismatches,
            duplicate_triplets=sum(c - 1 for c in triplet_counts.values() if c > 1),
            duplicate_context_answer=sum(c - 1 for c in ca_counts.values() if c > 1),
            duplicate_questions=sum(c - 1 for c in q_counts.values() if c > 1),
        )

    @staticmethod
    def _compute_pair_overlap(
        split_a: str,
        records_a: Sequence[PreparedQARecord],
        split_b: str,
        records_b: Sequence[PreparedQARecord],
        max_samples: int,
    ) -> CrossSplitOverlap:
        triplets_a = {_triplet_key(r) for r in records_a}
        triplets_b = {_triplet_key(r) for r in records_b}
        ca_a = {_ca_key(r) for r in records_a}
        ca_b = {_ca_key(r) for r in records_b}
        q_a = {_normalize_text(r.question) for r in records_a}
        q_b = {_normalize_text(r.question) for r in records_b}
        ctx_a = {_normalize_text(r.context) for r in records_a}
        ctx_b = {_normalize_text(r.context) for r in records_b}

        overlapping_questions = sorted(q_a & q_b)
        return CrossSplitOverlap(
            split_a=split_a,
            split_b=split_b,
            exact_triplet_overlap=len(triplets_a & triplets_b),
            context_answer_overlap=len(ca_a & ca_b),
            question_text_overlap=len(overlapping_questions),
            context_text_overlap=len(ctx_a & ctx_b),
            sample_overlapping_questions=overlapping_questions[:max_samples],
        )

    def validate_split_integrity(self, max_sample_overlaps: int = 10) -> DatasetIntegrityReport:
        """Runs non-destructive completeness, format, duplicate, and cross-split overlap checks."""
        splits = self.load_all_splits()
        split_stats = {
            split: self._compute_split_stats(split, self.get_split_path(split), records)
            for split, records in splits.items()
        }

        overlaps = [
            self._compute_pair_overlap("train", splits["train"], "validation", splits["validation"], max_sample_overlaps),
            self._compute_pair_overlap("train", splits["train"], "test", splits["test"], max_sample_overlaps),
            self._compute_pair_overlap("validation", splits["validation"], "test", splits["test"], max_sample_overlaps),
        ]

        has_missing = any(
            st.num_rows == 0 or st.empty_context > 0 or st.empty_answer > 0 or st.empty_question > 0
            for st in split_stats.values()
        )
        has_triplet_overlap = any(ov.exact_triplet_overlap > 0 for ov in overlaps)
        has_ca_overlap = any(ov.context_answer_overlap > 0 for ov in overlaps)
        has_q_overlap = any(ov.question_text_overlap > 0 for ov in overlaps)

        notes: List[str] = [
            "Existing prepared splits are loaded strictly read-only without modifying source files."
        ]
        if not has_triplet_overlap:
            notes.append("Zero exact (context, answer, question) triplet duplicates exist across splits.")
        if has_ca_overlap:
            notes.append(
                "Detected shared normalized (context, answer) pairs across splits despite distinct questions; "
                "all models should be evaluated on the exact same frozen splits and overlaps reported transparently."
            )
        if has_q_overlap:
            notes.append(
                "Detected shared normalized question strings across different contexts between splits; "
                "report both full test-split metrics and zero-question-overlap sensitivity if needed."
            )

        logger.info(
            "Dataset integrity verified read-only: rows=%s, triplet_overlap=%s, ca_overlap=%s, q_overlap=%s",
            {k: v.num_rows for k, v in split_stats.items()},
            has_triplet_overlap,
            has_ca_overlap,
            has_q_overlap,
        )

        return DatasetIntegrityReport(
            prepared_dir=str(self.prepared_dir),
            is_schema_valid=True,
            has_missing_values=has_missing,
            has_cross_split_triplet_overlap=has_triplet_overlap,
            has_cross_split_context_answer_overlap=has_ca_overlap,
            has_cross_split_question_overlap=has_q_overlap,
            split_stats=split_stats,
            cross_split_overlaps=overlaps,
            notes=notes,
        )

    def get_test_pairs(
        self,
        limit: Optional[int] = None,
        exclude_train_val_question_overlap: bool = False,
    ) -> List[PreparedQARecord]:
        """Returns deterministic test records shared identically across all compared models."""
        test_records = self.load_split("test")
        if exclude_train_val_question_overlap:
            seen_questions: Set[str] = set()
            for split_name in ("train", "validation"):
                seen_questions.update(_normalize_text(r.question) for r in self.load_split(split_name))
            test_records = [r for r in test_records if _normalize_text(r.question) not in seen_questions]

        if limit is not None:
            if limit < 0:
                raise ValueError(f"limit must be >= 0, got {limit}")
            return test_records[:limit]
        return test_records

    def audit_baseline_dataset_alignment(self) -> Dict[str, Any]:
        """Compares prepared JSON splits against Phase 1 processed CSV splits read-only."""
        alignment: Dict[str, Any] = {
            "prepared_dir": str(self.prepared_dir),
            "processed_dir": str(self.processed_dir),
            "splits": {},
        }
        for split in DATASET_SPLITS:
            prepared_records = self.load_split(split)
            prep_triplets = {_triplet_key(r) for r in prepared_records}

            csv_path = self.processed_dir / f"{split}.csv"
            if not csv_path.exists():
                alignment["splits"][split] = {
                    "prepared_rows": len(prepared_records),
                    "csv_exists": False,
                }
                continue

            df = pd.read_csv(csv_path)
            csv_triplets = {
                (
                    _normalize_text(row.get("support", "")),
                    _normalize_text(row.get("correct_answer", "")),
                    _normalize_text(row.get("question", "")),
                )
                for _, row in df.iterrows()
            }
            alignment["splits"][split] = {
                "prepared_rows": len(prepared_records),
                "csv_rows": len(df),
                "csv_exists": True,
                "csv_subset_of_prepared": csv_triplets.issubset(prep_triplets),
                "shared_triplets": len(csv_triplets & prep_triplets),
                "prepared_only_triplets": len(prep_triplets - csv_triplets),
                "csv_only_triplets": len(csv_triplets - prep_triplets),
            }
        return alignment

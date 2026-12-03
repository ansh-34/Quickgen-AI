"""Data Preparation Module for T5 Question Generation (Phase 2).

Converts raw SciQ examples into the sequence-to-sequence format required by T5:
Input:
    "generate question: context: {support} answer: {correct_answer}"
Target:
    "{question}"

Features:
- Robust validation: removes missing, empty, or whitespace-only fields
- Deduplication: eliminates redundant input-target pairs
- Split preservation: maintains official train, validation, and test splits without leakage
- Serialization: saves prepared splits to dataset/processed/question_generation/
- Reporting: detailed audit metrics of valid and filtered records
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import json

import pandas as pd
from datasets import Dataset, DatasetDict

from src.config import (
    DATASET_SPLITS,
    PREPARED_DATA_DIR,
    QUESTION_PROMPT_PREFIX,
    get_logger,
)
from src.question_generation.dataset_loader import SciQDatasetLoader

logger = get_logger("DataPreparation")


@dataclass
class PreparedExample:
    """Represents a single cleaned and formatted question generation example."""

    source_text: str
    target_text: str
    context: str
    answer: str
    question: str
    split: str

    def to_dict(self) -> Dict[str, str]:
        """Converts to dictionary representation."""
        return asdict(self)


class QuestionDataPreparator:
    """Transforms raw QA records into formatted T5 input/target pairs."""

    def __init__(
        self,
        output_dir: Optional[Union[str, Path]] = None,
        min_context_chars: int = 15,
        min_answer_chars: int = 1,
        min_question_chars: int = 10,
    ) -> None:
        """Initializes the data preparator.

        Args:
            output_dir: Directory where prepared splits are saved.
            min_context_chars: Minimum character length for valid context.
            min_answer_chars: Minimum character length for valid answer.
            min_question_chars: Minimum character length for valid question.
        """
        self.output_dir = Path(output_dir).resolve() if output_dir else PREPARED_DATA_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.min_context_chars = min_context_chars
        self.min_answer_chars = min_answer_chars
        self.min_question_chars = min_question_chars

    @staticmethod
    def format_input(context: str, answer: str) -> str:
        """Formats the input prompt for T5 conditional generation.

        Format:
            "generate question: context: {context} answer: {answer}"
        """
        clean_ctx = " ".join(context.strip().split())
        clean_ans = " ".join(answer.strip().split())
        return f"generate question: context: {clean_ctx} answer: {clean_ans}"

    @staticmethod
    def format_target(question: str) -> str:
        """Cleans and standardizes the target question."""
        return " ".join(question.strip().split())

    def is_valid_record(
        self, context: Any, answer: Any, question: Any
    ) -> Tuple[bool, str]:
        """Checks if a record satisfies all validity criteria.

        Returns:
            Tuple of (is_valid, reason_if_invalid).
        """
        if context is None or pd.isna(context):
            return False, "missing_context"
        if answer is None or pd.isna(answer):
            return False, "missing_answer"
        if question is None or pd.isna(question):
            return False, "missing_question"

        ctx_str = str(context).strip()
        ans_str = str(answer).strip()
        q_str = str(question).strip()

        if len(ctx_str) < self.min_context_chars:
            return False, "short_context"
        if len(ans_str) < self.min_answer_chars:
            return False, "short_answer"
        if len(q_str) < self.min_question_chars:
            return False, "short_question"

        return True, "valid"

    def prepare_split(
        self,
        records: Union[List[Dict[str, Any]], pd.DataFrame, Dataset],
        split_name: str,
    ) -> Tuple[List[PreparedExample], Dict[str, int]]:
        """Cleans, formats, and deduplicates records for a single split.

        Args:
            records: Iterable of raw records with support, correct_answer, question.
            split_name: Name of the split ('train', 'validation', 'test').

        Returns:
            Tuple of (prepared_examples_list, audit_stats_dict).
        """
        logger.info("Preparing split '%s'...", split_name)
        if isinstance(records, Dataset):
            df = records.to_pandas()
        elif isinstance(records, pd.DataFrame):
            df = records.copy()
        elif isinstance(records, list):
            df = pd.DataFrame(records)
        else:
            raise TypeError(f"Unsupported record format: {type(records)}")

        initial_count = len(df)
        prepared_examples: List[PreparedExample] = []
        seen_inputs: set = set()

        stats = {
            "initial_records": initial_count,
            "valid_records": 0,
            "filtered_missing_or_short": 0,
            "filtered_duplicates": 0,
        }

        for _, row in df.iterrows():
            ctx = row.get("support", "")
            ans = row.get("correct_answer", "")
            q = row.get("question", "")

            valid, reason = self.is_valid_record(ctx, ans, q)
            if not valid:
                stats["filtered_missing_or_short"] += 1
                continue

            src_text = self.format_input(str(ctx), str(ans))
            tgt_text = self.format_target(str(q))

            # Deduplication key across source and target
            dedup_key = (src_text.lower(), tgt_text.lower())
            if dedup_key in seen_inputs:
                stats["filtered_duplicates"] += 1
                continue

            seen_inputs.add(dedup_key)
            example = PreparedExample(
                source_text=src_text,
                target_text=tgt_text,
                context=str(ctx).strip(),
                answer=str(ans).strip(),
                question=tgt_text,
                split=split_name,
            )
            prepared_examples.append(example)

        stats["valid_records"] = len(prepared_examples)
        logger.info(
            "Split '%s' prepared: %d valid records retained from %d initial (filtered: %d invalid/empty, %d duplicates).",
            split_name,
            stats["valid_records"],
            stats["initial_records"],
            stats["filtered_missing_or_short"],
            stats["filtered_duplicates"],
        )
        return prepared_examples, stats

    def prepare_and_save_all(
        self,
        loader: Optional[SciQDatasetLoader] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Processes all official SciQ splits, saves them to disk, and returns summary.

        Args:
            loader: Optional SciQDatasetLoader instance.

        Returns:
            Dictionary containing audit statistics and output paths for all splits.
        """
        if loader is None:
            loader = SciQDatasetLoader()

        raw_splits = loader.load_splits()
        all_summaries: Dict[str, Dict[str, Any]] = {}

        for split in DATASET_SPLITS:
            examples, stats = self.prepare_split(raw_splits[split], split_name=split)

            # Persist prepared split to JSON and CSV
            json_path = self.output_dir / f"{split}_prepared.json"
            csv_path = self.output_dir / f"{split}_prepared.csv"

            dict_records = [ex.to_dict() for ex in examples]
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(dict_records, f, indent=2, ensure_ascii=False)

            df_prepared = pd.DataFrame(dict_records)
            df_prepared.to_csv(csv_path, index=False, encoding="utf-8")

            stats["json_path"] = str(json_path)
            stats["csv_path"] = str(csv_path)
            all_summaries[split] = stats

            logger.info("Saved prepared '%s' split to %s and %s", split, json_path.name, csv_path.name)

        summary_file = self.output_dir / "preparation_summary.json"
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(all_summaries, f, indent=2)

        logger.info("Data preparation completed. Summary saved to %s", summary_file)
        return all_summaries

    def load_prepared_split(
        self, split_name: str, as_dataset: bool = True
    ) -> Union[Dataset, pd.DataFrame]:
        """Loads an already prepared split from disk.

        Args:
            split_name: 'train', 'validation', or 'test'.
            as_dataset: If True, returns Hugging Face Dataset; else pandas DataFrame.

        Returns:
            Dataset or DataFrame containing prepared examples.
        """
        json_path = self.output_dir / f"{split_name}_prepared.json"
        if not json_path.exists():
            logger.info("Prepared split '%s' not found on disk. Generating now...", split_name)
            self.prepare_and_save_all()

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        df = pd.DataFrame(data)
        if as_dataset:
            return Dataset.from_pandas(df)
        return df


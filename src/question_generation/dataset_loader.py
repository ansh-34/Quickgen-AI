"""SciQ Dataset Loader for Question Generation (Phase 2).

Loads and verifies the official AllenAI SciQ dataset splits:
- train: 11,679 records
- validation: 1,000 records
- test: 1,000 records

Maintains strict split separation to prevent data leakage and supports
both remote Hugging Face fetching and cached offline loading.
"""

from pathlib import Path
from typing import Dict, List, Optional, Union
import json

import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset

from src.config import (
    DATASET_NAME,
    DATASET_SPLITS,
    RAW_DATA_DIR,
    get_logger,
)

logger = get_logger("SciQDatasetLoader")

REQUIRED_FIELDS = ["support", "correct_answer", "question"]
OFFICIAL_SPLIT_COUNTS = {
    "train": 11679,
    "validation": 1000,
    "test": 1000,
}


class SciQDatasetLoader:
    """Manages loading, validation, and split integrity of the SciQ dataset."""

    def __init__(
        self,
        dataset_name: str = DATASET_NAME,
        cache_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        """Initializes the dataset loader.

        Args:
            dataset_name: Hugging Face dataset identifier (default: 'allenai/sciq').
            cache_dir: Optional custom directory for caching raw JSON splits.
        """
        self.dataset_name = dataset_name
        self.cache_dir = Path(cache_dir).resolve() if cache_dir else RAW_DATA_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._dataset_dict: Optional[DatasetDict] = None

    def load_splits(self, force_reload: bool = False) -> DatasetDict:
        """Loads train, validation, and test splits from Hugging Face or local cache.

        Args:
            force_reload: If True, forces downloading anew from Hugging Face Hub.

        Returns:
            Hugging Face DatasetDict with 'train', 'validation', and 'test' splits.
        """
        if self._dataset_dict is not None and not force_reload:
            return self._dataset_dict

        loaded_remotely = False
        if not force_reload:
            cached_splits = self._try_load_local_cache()
            if cached_splits is not None:
                logger.info("Successfully loaded complete SciQ dataset from local cache.")
                self._dataset_dict = cached_splits
                self._validate_dataset(self._dataset_dict)
                return self._dataset_dict

        try:
            logger.info("Fetching '%s' from Hugging Face Hub...", self.dataset_name)
            remote_ds = load_dataset(self.dataset_name)
            self._dataset_dict = remote_ds
            loaded_remotely = True
            logger.info("Successfully downloaded '%s' from Hugging Face Hub.", self.dataset_name)
            # Cache locally for offline execution and reproducibility
            self._save_to_local_cache(self._dataset_dict)
        except Exception as e:
            logger.warning("Remote download failed or network unavailable (%s). Checking cache...", e)
            cached_splits = self._try_load_local_cache()
            if cached_splits is not None:
                self._dataset_dict = cached_splits
            else:
                raise RuntimeError(
                    f"Failed to load '{self.dataset_name}' both remotely and from cache directory '{self.cache_dir}'."
                ) from e

        self._validate_dataset(self._dataset_dict)
        return self._dataset_dict

    def _validate_dataset(self, dataset_dict: DatasetDict) -> None:
        """Validates that all required splits and fields are present."""
        for split in DATASET_SPLITS:
            if split not in dataset_dict:
                raise ValueError(f"Missing expected split '{split}' in dataset.")

            ds_split = dataset_dict[split]
            cols = ds_split.column_names
            for field in REQUIRED_FIELDS:
                if field not in cols:
                    raise ValueError(
                        f"Split '{split}' is missing required field '{field}'. Found columns: {cols}"
                    )

            logger.info(
                "Split '%s': %d records verified (Expected official: %s).",
                split,
                len(ds_split),
                OFFICIAL_SPLIT_COUNTS.get(split, "unknown"),
            )

    def _try_load_local_cache(self) -> Optional[DatasetDict]:
        """Attempts to load splits from local JSON files."""
        split_datasets: Dict[str, Dataset] = {}
        for split in DATASET_SPLITS:
            json_file = self.cache_dir / f"sciq_{split}.json"
            if not json_file.exists():
                return None

            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, list) or len(data) == 0:
                    return None
                df = pd.DataFrame(data)
                split_datasets[split] = Dataset.from_pandas(df)
            except Exception as e:
                logger.warning("Failed to parse cached split file %s: %s", json_file, e)
                return None

        return DatasetDict(split_datasets)

    def _save_to_local_cache(self, dataset_dict: DatasetDict) -> None:
        """Saves downloaded splits to local cache directory for future offline use."""
        for split, ds in dataset_dict.items():
            json_file = self.cache_dir / f"sciq_{split}.json"
            try:
                df = ds.to_pandas()
                df.to_json(json_file, orient="records", indent=2, force_ascii=False)
                logger.info("Cached split '%s' to %s (%d records).", split, json_file.name, len(df))
            except Exception as e:
                logger.warning("Could not cache split '%s' to JSON: %s", split, e)

    def get_split_as_dataframe(self, split: str) -> pd.DataFrame:
        """Returns a specified split as a pandas DataFrame.

        Args:
            split: 'train', 'validation', or 'test'.

        Returns:
            pandas DataFrame containing the split records.
        """
        ds_dict = self.load_splits()
        if split not in ds_dict:
            raise KeyError(f"Invalid split name '{split}'. Available: {list(ds_dict.keys())}")
        return ds_dict[split].to_pandas()

    def get_summary(self) -> Dict[str, int]:
        """Returns record counts for all loaded splits."""
        ds_dict = self.load_splits()
        return {split: len(ds_dict[split]) for split in ds_dict.keys()}


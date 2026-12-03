"""Unit tests for SciQ Dataset Loading module."""

import pytest
import pandas as pd
from datasets import DatasetDict

from src.question_generation.dataset_loader import (
    OFFICIAL_SPLIT_COUNTS,
    REQUIRED_FIELDS,
    SciQDatasetLoader,
)


@pytest.fixture
def loader():
    """Provides a SciQDatasetLoader instance."""
    return SciQDatasetLoader()


def test_dataset_loader_splits_exist(loader):
    """Verifies all official splits (train, validation, test) are loaded."""
    splits = loader.load_splits()
    assert isinstance(splits, DatasetDict)
    for split_name in ["train", "validation", "test"]:
        assert split_name in splits
        assert len(splits[split_name]) > 0


def test_dataset_loader_split_counts(loader):
    """Verifies that split record counts match official benchmarks."""
    summary = loader.get_summary()
    assert summary["train"] == OFFICIAL_SPLIT_COUNTS["train"]
    assert summary["validation"] == OFFICIAL_SPLIT_COUNTS["validation"]
    assert summary["test"] == OFFICIAL_SPLIT_COUNTS["test"]


def test_dataset_loader_required_fields(loader):
    """Verifies that all required fields exist in each split."""
    splits = loader.load_splits()
    for split_name, ds in splits.items():
        cols = set(ds.column_names)
        for field in REQUIRED_FIELDS:
            assert field in cols, f"Field '{field}' missing in '{split_name}'"


def test_dataset_loader_dataframe_export(loader):
    """Verifies conversion of a split to pandas DataFrame."""
    val_df = loader.get_split_as_dataframe("validation")
    assert isinstance(val_df, pd.DataFrame)
    assert len(val_df) == OFFICIAL_SPLIT_COUNTS["validation"]
    assert "support" in val_df.columns
    assert "correct_answer" in val_df.columns
    assert "question" in val_df.columns


def test_dataset_loader_invalid_split(loader):
    """Verifies that requesting an invalid split raises KeyError."""
    with pytest.raises(KeyError):
        loader.get_split_as_dataframe("non_existent_split")


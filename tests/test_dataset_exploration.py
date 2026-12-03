"""Unit tests for Phase 1 SciQ Dataset Exploration, Cleaning, and Export."""

from pathlib import Path
import json
import pandas as pd
import pytest

from src.dataset_exploration import REQUIRED_SCIQ_COLUMNS, SciQDatasetManager


def test_official_sciq_loading_from_local_cache():
    """Verifies that SciQDatasetManager loads official sciq_*.json splits (11,679 / 1,000 / 1,000)."""
    manager = SciQDatasetManager()
    dfs = manager.download_dataset(prefer_local_official=True)

    assert set(dfs.keys()) == {"train", "validation", "test"}
    assert len(dfs["train"]) == 11679
    assert len(dfs["validation"]) == 1000
    assert len(dfs["test"]) == 1000
    for split, df in dfs.items():
        for col in REQUIRED_SCIQ_COLUMNS:
            assert col in df.columns, f"Missing column '{col}' in split '{split}'"


def test_clean_splits_removes_missing_and_duplicates(tmp_path: Path):
    """Verifies independent removal of missing fields and duplicate questions per split."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir()

    train_rows = [
        {
            "support": "Photosynthesis occurs in chloroplasts inside plant cells.",
            "question": "Where does photosynthesis occur?",
            "correct_answer": "chloroplasts",
            "distractor1": "mitochondria",
            "distractor2": "ribosomes",
            "distractor3": "vacuoles",
        },
        # Duplicate question (different casing/whitespace)
        {
            "support": "Photosynthesis occurs in chloroplasts inside plant cells.",
            "question": "  where does   photosynthesis occur? ",
            "correct_answer": "chloroplasts",
            "distractor1": "mitochondria",
            "distractor2": "ribosomes",
            "distractor3": "vacuoles",
        },
        # Missing support
        {
            "support": "",
            "question": "What organelle produces ATP?",
            "correct_answer": "mitochondria",
            "distractor1": "golgi",
            "distractor2": "nucleus",
            "distractor3": "lysosome",
        },
    ]
    val_rows = [
        {
            "support": "Gravity keeps planets in orbit around the Sun.",
            "question": "Where does photosynthesis occur?",  # Same question as train, allowed across independent splits
            "correct_answer": "chloroplasts",
            "distractor1": "a",
            "distractor2": "b",
            "distractor3": "c",
        }
    ]
    test_rows = [
        {
            "support": "Nitrogen makes up 78 percent of Earth's atmosphere.",
            "question": "What gas is most abundant in Earth's atmosphere?",
            "correct_answer": "nitrogen",
            "distractor1": "oxygen",
            "distractor2": "argon",
            "distractor3": "helium",
        }
    ]

    for split_name, rows in [("train", train_rows), ("validation", val_rows), ("test", test_rows)]:
        with open(raw_dir / f"sciq_{split_name}.json", "w", encoding="utf-8") as f:
            json.dump(rows, f)

    manager = SciQDatasetManager(raw_dir=raw_dir, processed_dir=proc_dir)
    manager.download_dataset(prefer_local_official=True)
    report = manager.clean_splits()

    assert report["train"]["initial_records"] == 3
    assert report["train"]["removed_missing_or_empty"] == 1
    assert report["train"]["removed_duplicates"] == 1
    assert report["train"]["retained_records"] == 1
    # Validation kept independently
    assert report["validation"]["retained_records"] == 1
    assert report["test"]["retained_records"] == 1

    saved = manager.save_processed_csvs(clean_before_save=False)
    assert (proc_dir / "train.csv").exists()
    assert (proc_dir / "dataset_summary.json").exists()
    assert len(pd.read_csv(saved["train"])) == 1

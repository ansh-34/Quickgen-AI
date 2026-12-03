"""Secure temporary upload storage with guaranteed cleanup."""

from contextlib import contextmanager
from pathlib import Path
import time
from typing import Iterator, Optional
import uuid

from backend.app.core.config import settings
from backend.app.core.logging import get_backend_logger

logger = get_backend_logger("quizgen.backend.cleanup")


@contextmanager
def temporary_upload_file(
    extension: str,
    payload: bytes,
    base_dir: Optional[Path] = None,
) -> Iterator[Path]:
    """Writes uploaded bytes to a unique temporary file and guarantees deletion on exit."""
    target_dir = Path(base_dir or settings.temp_upload_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_ext = extension if extension.startswith(".") else f".{extension}"
    temp_path = (target_dir / f"upload_{uuid.uuid4().hex}{safe_ext}").resolve()

    if temp_path.parent != target_dir:
        raise ValueError("Resolved temporary path escaped temp upload directory.")

    try:
        temp_path.write_bytes(payload)
        yield temp_path
    finally:
        try:
            if temp_path.exists():
                temp_path.unlink()
        except OSError as exc:
            logger.warning("Failed to clean up temporary file '%s': %s", temp_path.name, exc)


def purge_stale_temp_files(max_age_seconds: int = 3600, base_dir: Optional[Path] = None) -> int:
    """Removes orphaned temporary upload files older than max_age_seconds."""
    target_dir = Path(base_dir or settings.temp_upload_dir).resolve()
    if not target_dir.is_dir():
        return 0
    cutoff = time.time() - max_age_seconds
    removed = 0
    for item in target_dir.iterdir():
        if item.is_file() and item.name.startswith("upload_"):
            try:
                if item.stat().st_mtime < cutoff:
                    item.unlink()
                    removed += 1
            except OSError:
                continue
    return removed

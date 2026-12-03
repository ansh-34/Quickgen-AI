"""Strict filename sanitization, file-size enforcement, and content validation."""

import io
from pathlib import Path
import re
from typing import Tuple
import zipfile

from backend.app.core.config import settings
from backend.app.core.exceptions import InvalidUploadError

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(raw_filename: str) -> Tuple[str, str]:
    """Sanitizes a client-supplied filename and prevents path traversal.

    Returns:
        Tuple of (safe_filename, lowercase_extension).
    """
    if not raw_filename or "\x00" in raw_filename:
        raise InvalidUploadError("Invalid or missing filename.", status_code=400)

    # Reject explicit directory traversal markers before stripping path components
    normalized_raw = raw_filename.replace("\\", "/")
    if ".." in normalized_raw.split("/"):
        raise InvalidUploadError("Invalid filename path traversal sequence.", status_code=400)

    base_name = Path(normalized_raw).name.strip()
    if not base_name or base_name in {".", ".."}:
        raise InvalidUploadError("Invalid filename.", status_code=400)

    ext = Path(base_name).suffix.lower()
    if ext not in settings.allowed_extensions:
        allowed_str = ", ".join(settings.allowed_extensions)
        raise InvalidUploadError(
            f"Unsupported file format '{ext or 'none'}'. Allowed formats: {allowed_str}.",
            status_code=400,
            error_code="unsupported_file_format",
        )

    stem = _SAFE_FILENAME_RE.sub("_", Path(base_name).stem).strip("._-") or "uploaded_document"
    safe_name = f"{stem[:100]}{ext}"
    return safe_name, ext


def validate_upload_content(filename: str, content: bytes, max_size_bytes: int | None = None) -> Tuple[str, str]:
    """Validates filename, byte length, and file-type signatures before extraction."""
    safe_name, ext = sanitize_filename(filename)
    size_limit = max_size_bytes if max_size_bytes is not None else settings.max_upload_size_bytes

    if not content or len(content) == 0:
        raise InvalidUploadError(
            "Uploaded file is empty.",
            status_code=422,
            error_code="empty_file",
        )

    if len(content) > size_limit:
        max_mb = round(size_limit / (1024 * 1024), 1)
        raise InvalidUploadError(
            f"Uploaded file exceeds the maximum allowed size of {max_mb} MB.",
            status_code=413,
            error_code="file_too_large",
        )

    if ext == ".pdf":
        header = content[:1024].lstrip()
        if not header.startswith(b"%PDF-"):
            raise InvalidUploadError(
                "Uploaded file does not appear to be a valid PDF document.",
                status_code=400,
                error_code="invalid_file_content",
            )
    elif ext in {".docx", ".pptx"}:
        if not content.startswith(b"PK\x03\x04"):
            raise InvalidUploadError(
                f"Uploaded {ext.upper()} file is corrupted or not a valid Office archive.",
                status_code=400,
                error_code="invalid_file_content",
            )
        try:
            with zipfile.ZipFile(io.BytesIO(content), "r") as zf:
                names = zf.namelist()
        except zipfile.BadZipFile as exc:
            raise InvalidUploadError(
                f"Uploaded {ext.upper()} file archive is unreadable.",
                status_code=400,
                error_code="invalid_file_content",
            ) from exc

        expected_prefix = "word/" if ext == ".docx" else "ppt/"
        if not any(name.startswith(expected_prefix) for name in names):
            raise InvalidUploadError(
                f"Uploaded archive is not a valid {ext.upper()} document.",
                status_code=400,
                error_code="invalid_file_content",
            )
    elif ext == ".txt":
        if b"\x00" in content[:4096]:
            raise InvalidUploadError(
                "Uploaded TXT file appears to contain binary content.",
                status_code=400,
                error_code="invalid_file_content",
            )
        decoded = None
        for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
            try:
                decoded = content.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if decoded is None or not decoded.strip():
            raise InvalidUploadError(
                "Uploaded text document contains no readable text.",
                status_code=422,
                error_code="empty_document",
            )

    return safe_name, ext

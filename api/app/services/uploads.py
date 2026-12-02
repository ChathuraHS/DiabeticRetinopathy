"""Safe handling of uploaded images.

The upload is size-limited, identified by its content (magic bytes, not by the
client's file name or content type), written to a private temporary file for
the SDK to validate and read, and deleted immediately afterwards.
"""

from __future__ import annotations

import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import UploadFile

from ..errors import APIError

CHUNK_SIZE = 1024 * 1024
SIGNATURES = {b"\xff\xd8\xff": ".jpg", b"\x89PNG\r\n\x1a\n": ".png"}


def detect_extension(header: bytes) -> str | None:
    """``.jpg`` or ``.png`` when the first bytes match, otherwise ``None``."""
    return next((ext for signature, ext in SIGNATURES.items() if header.startswith(signature)), None)


@asynccontextmanager
async def stored_upload(file: UploadFile, max_bytes: int) -> AsyncIterator[Path]:
    """Yield the path of a temporary copy of the upload; always delete it afterwards.

    Raises:
        APIError 413: the upload is larger than ``max_bytes``.
        APIError 415: the content is not a JPEG or PNG.
        APIError 422: the upload is empty.
    """
    first = await file.read(CHUNK_SIZE)
    if not first:
        raise APIError(422, "empty_file", "The uploaded file is empty.")
    extension = detect_extension(first)
    if extension is None:
        raise APIError(415, "unsupported_media_type", "Only JPEG and PNG images are supported.")

    descriptor, name = tempfile.mkstemp(suffix=extension, prefix="dr_upload_")
    path = Path(name)
    try:
        total = 0
        with os.fdopen(descriptor, "wb") as output:
            chunk = first
            while chunk:
                total += len(chunk)
                if total > max_bytes:
                    raise APIError(413, "payload_too_large", f"Upload exceeds the {max_bytes // (1024 * 1024)} MB limit.")
                output.write(chunk)
                chunk = await file.read(CHUNK_SIZE)
        yield path
    finally:
        path.unlink(missing_ok=True)
        await file.close()

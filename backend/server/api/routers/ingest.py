from __future__ import annotations
import hashlib
import logging
from uuid import UUID

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from kombu.exceptions import OperationalError
from redis.exceptions import RedisError

from ...services.documents import EmptyDocument, index_document
from ...tasks.ingest import index_upload
from ...core.config import settings

logger = logging.getLogger(__name__)

router = APIRouter()


class IngestResponse(BaseModel):
    ok: bool
    document_id: int
    document_hash: str
    filename: str
    chunks: int


def _stable_document_id(filename: str, document_hash: str) -> int:
    """Build a deterministic integer identifier for a document."""
    hasher = hashlib.blake2b(digest_size=16)  # 16 bytes for fewer collisions
    hasher.update(filename.encode("utf-8", errors="replace"))
    hasher.update(b"\0")
    hasher.update(document_hash.encode("ascii"))
    return int.from_bytes(hasher.digest(), "big", signed=False)


@router.post("", response_model=IngestResponse, tags=["ingest"])
async def ingest_file(file: UploadFile = File(...)) -> IngestResponse:
    content_bytes = await read_upload(file)
    return await run_in_threadpool(process, file, content_bytes)


async def read_upload(file: UploadFile) -> bytes:
    content_bytes = await file.read(settings.MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if not content_bytes:
        raise HTTPException(400, "Empty file")

    # Validate file size
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    if len(content_bytes) > max_bytes:
        raise HTTPException(
            413,
            f"File too large: {len(content_bytes)} bytes "
            f"(max {settings.MAX_UPLOAD_MB} MB)",
        )

    return content_bytes


def process(file: UploadFile, content_bytes: bytes) -> IngestResponse:
    try:
        text = content_bytes.decode("utf-8", errors="replace")
        if "\ufffd" in text:
            logger.warning(
                "File %s contains non-UTF-8 bytes (replaced with U+FFFD)",
                file.filename,
            )
    except Exception as e:
        raise HTTPException(400, f"Decode error: {e}")

    document_hash = hashlib.sha256(content_bytes).hexdigest()
    document_size = len(content_bytes)
    content_type = file.content_type or "application/octet-stream"

    filename = file.filename or ""

    document_id = _stable_document_id(filename, document_hash)

    try:
        n = index_document(
            document_id, filename, text, document_hash, document_size, content_type
        )
    except EmptyDocument as exc:
        raise HTTPException(400, str(exc)) from exc

    return IngestResponse(
        ok=True,
        document_id=document_id,
        document_hash=document_hash,
        filename=filename,
        chunks=n,
    )


@router.post("/jobs", status_code=202, tags=["ingest"])
async def enqueue(file: UploadFile = File(...)) -> dict[str, str]:
    if settings.VECTOR_BACKEND.lower() != "qdrant":
        raise HTTPException(503, "Background indexing requires Qdrant")
    raw = await read_upload(file)
    digest = hashlib.sha256(raw).hexdigest()
    filename = file.filename or ""
    args = (
        _stable_document_id(filename, digest),
        filename,
        raw.decode("utf-8", "replace"),
        digest,
        len(raw),
        file.content_type or "application/octet-stream",
    )
    try:
        job = await run_in_threadpool(
            index_upload.apply_async,
            args=args,
            retry=False,
            argsrepr="(document omitted)",
        )
    except (OperationalError, RedisError) as exc:
        raise HTTPException(503, "Indexing queue unavailable") from exc
    return {"job_id": job.id}


@router.get("/jobs/{job_id}", tags=["ingest"])
def progress(job_id: UUID) -> dict[str, str | int]:
    try:
        job = index_upload.AsyncResult(str(job_id))
        state = job.state
        if state == "SUCCESS":
            return {"state": state, "chunks": job.result["chunks"]}
        return {"state": state}
    except (OperationalError, RedisError) as exc:
        raise HTTPException(503, "Job status unavailable") from exc

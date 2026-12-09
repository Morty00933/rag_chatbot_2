from .celery_app import celery_app
from ..services.documents import index_document


@celery_app.task(name="ingest.upload", track_started=True)
def index_upload(
    doc_id: int, filename: str, content: str, digest: str, size: int, content_type: str
) -> dict[str, int]:
    count = index_document(
        doc_id, filename, content, digest, size, content_type, shared=True
    )
    return {"chunks": count}


@celery_app.task(name="ingest.text")
def ingest_text(doc_id: int, filename: str, content: str) -> dict[str, int | bool]:
    import hashlib

    raw = content.encode()
    count = index_document(
        doc_id,
        filename,
        content,
        hashlib.sha256(raw).hexdigest(),
        len(raw),
        "text/plain",
    )
    return {"ok": True, "doc_id": doc_id, "chunks": count}

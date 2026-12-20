from types import SimpleNamespace
from uuid import uuid4

import pytest
from kombu.exceptions import OperationalError
from fastapi.testclient import TestClient
from server.api.routers import ingest
from server.main import app
from server.tasks.ingest import index_upload

client = TestClient(app)
files = {"file": ("sample.md", b"sample", "text/plain")}


def test_real_redis_transport_loads_before_publish(monkeypatch):
    """Keep Kombu's driver compatibility check, stub only the network ping."""
    from kombu import Connection
    from redis import Redis

    calls = []

    def ping(client):
        calls.append(client)
        return True

    monkeypatch.setattr(Redis, "ping", ping)
    with Connection("redis://127.0.0.1:1/0", connect_timeout=1) as broker:
        broker.connect()
        assert calls


def test_enqueue_and_status(monkeypatch):
    identifier = str(uuid4())
    monkeypatch.setattr(ingest.settings, "VECTOR_BACKEND", "qdrant")
    seen = {}

    def send(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(id=identifier)

    monkeypatch.setattr(index_upload, "apply_async", send)
    response = client.post("/ingest/jobs", files=files)
    assert response.status_code == 202
    assert response.json() == {"job_id": identifier}
    assert seen["args"][1:3] == ("sample.md", "sample")
    assert seen["args"][4:] == (6, "text/plain")
    with pytest.raises(RuntimeError, match="shared"):
        from server.services import documents
        from server.services.vectorstore import InMemoryVectorStore

        monkeypatch.setattr(
            documents, "get_vectorstore", lambda: InMemoryVectorStore(384)
        )
        index_upload.run(
            1,
            "doc.md",
            "Example content for a shared index. " * 3,
            "hash",
            108,
            "text/plain",
        )
    for state in ("PENDING", "FAILURE", "SUCCESS"):
        job = SimpleNamespace(state=state, result={"chunks": 2, "private": "hidden"})
        monkeypatch.setattr(index_upload, "AsyncResult", lambda key, value=job: value)
        expected: dict[str, str | int] = {"state": state}
        if state == "SUCCESS":
            expected["chunks"] = 2
        assert client.get("/ingest/jobs/" + identifier).json() == expected


def test_reject_invalid_or_unavailable(monkeypatch):
    monkeypatch.setattr(ingest.settings, "VECTOR_BACKEND", "memory")
    assert client.post("/ingest/jobs", files=files).status_code == 503
    monkeypatch.setattr(ingest.settings, "VECTOR_BACKEND", "qdrant")
    assert (
        client.post("/ingest/jobs", files={"file": ("empty", b"")}).status_code == 400
    )
    assert client.get("/ingest/jobs/bad").status_code == 422

    def offline(**kwargs):
        raise OperationalError("private connection details")

    monkeypatch.setattr(index_upload, "apply_async", offline)
    response = client.post("/ingest/jobs", files=files)
    assert response.status_code == 503
    assert "private" not in response.text


def test_worker_indexes_searchable_chunks(monkeypatch, tmp_path):
    from server import db
    from server.services import documents
    from server.services.vectorstore import QdrantVS
    from qdrant_client import QdrantClient
    from hashlib import sha256

    monkeypatch.setattr(documents.settings, "EMBED_PROVIDER", "hash")
    store = QdrantVS.__new__(QdrantVS)
    store.client = QdrantClient(":memory:")
    store.collection = "test"
    store.dim = 384
    store._ensure_collection()
    monkeypatch.setattr(documents, "get_vectorstore", lambda: store)
    monkeypatch.setattr(db.settings, "DOCSTORE_PATH", str(tmp_path))
    content = "A document about indexing in Qdrant and retrieving the original text."
    digest = sha256(content.encode()).hexdigest()
    doc_id = ingest._stable_document_id("sample.md", digest)
    result = index_upload.apply(
        args=(doc_id, "sample.md", content, digest, len(content), "text/plain"),
        throw=True,
    )
    assert result.result == {"chunks": 1}
    # Повторная доставка той же задачи не дублирует фрагменты.
    index_upload.run(doc_id, "sample.md", content, digest, len(content), "text/plain")
    assert store.client.count("test", exact=True).count == 1
    vector = documents.get_embeddings().embed(["sample"])[0]
    meta, _ = store.search(vector, 1)[0]
    assert int(meta["document_id"]) == doc_id
    assert db.get_docstore().get(meta["chunk_id"])["text"] == content
    from server.api.routers import admin

    monkeypatch.setattr(admin, "get_vectorstore", lambda: store)
    assert (
        client.get("/admin/documents").json()["documents"][0]["document_id"] == doc_id
    )
    assert client.post("/admin/reindex").json()["chunks"] == 1
    assert client.delete(f"/admin/documents/{doc_id}").json()["deleted_chunks"] == 1
    assert store.client.count("test", exact=True).count == 0
    assert client.get("/admin/documents").json()["documents"] == []
    store.client.close()


def test_metrics_preserve_exception(monkeypatch):
    def fail(*args):
        raise RuntimeError("index unavailable")

    monkeypatch.setattr(ingest, "index_document", fail)
    with pytest.raises(RuntimeError, match="index unavailable"):
        client.post("/ingest", files=files)


@pytest.mark.parametrize("route", ["/ingest", "/ingest/jobs"])
@pytest.mark.parametrize("raw", [bytes([255]) * 60, bytes(60), b" " * 60])
def test_bad_files_never_indexed(monkeypatch, route, raw):
    def unexpected(*args, **kwargs):
        pytest.fail("invalid upload reached index or broker")

    monkeypatch.setattr(ingest.settings, "VECTOR_BACKEND", "qdrant")
    monkeypatch.setattr(ingest, "index_document", unexpected)
    monkeypatch.setattr(index_upload, "apply_async", unexpected)
    assert client.post(route, files={"file": ("bad.txt", raw)}).status_code == 400


def test_delete_can_be_retried(monkeypatch, tmp_path):
    from server import db
    from server.api.routers import admin

    monkeypatch.setattr(db.settings, "DOCSTORE_PATH", str(tmp_path))
    db.get_docstore().put("42:0", {"meta": {"document_id": 42}, "text": "test"})
    store = admin.get_vectorstore()

    def fail(ids):
        raise RuntimeError("internal detail")

    with monkeypatch.context() as patch:
        patch.setattr(store, "delete", fail)
        response = client.delete("/admin/documents/42")
        assert response.status_code == 500
        assert "internal detail" not in response.text
        assert db.get_docstore().get("42:0")
    assert client.delete("/admin/documents/42").status_code == 200
    assert client.delete("/admin/documents/42").status_code == 404


@pytest.mark.parametrize("backend", ["memory", "qdrant"])
@pytest.mark.parametrize("failure", [None, "upsert", "vector_delete", "file_delete"])
def test_replay_shorter_split_removes_only_obsolete_chunks(
    backend, failure, monkeypatch, tmp_path
):
    from hashlib import sha256

    from qdrant_client import QdrantClient

    from server import db
    from server.services import documents
    from server.services.vectorstore import InMemoryVectorStore, QdrantVS

    monkeypatch.setattr(db.settings, "DOCSTORE_PATH", str(tmp_path))
    monkeypatch.setattr(documents.settings, "EMBED_PROVIDER", "hash")
    local = db.get_docstore()
    if backend == "qdrant":
        store = QdrantVS.__new__(QdrantVS)
        store.client = QdrantClient(":memory:")
        store.collection = "replay"
        store.dim = 384
        store._ensure_collection()
    else:
        store = InMemoryVectorStore(384)
    monkeypatch.setattr(documents, "get_vectorstore", lambda: store)

    # 42 and 420 share a numeric prefix. Only 42 is reprocessed.
    source = "alpha beta gamma"
    digest = sha256(source.encode()).hexdigest()

    def upload(doc_id):
        args = (doc_id, f"{doc_id}.txt", source, digest, len(source), "text/plain")
        if backend == "qdrant":
            return index_upload.run(*args)["chunks"]
        return documents.index_document(*args)

    def check_keys(expected):
        assert set(local.keys()) == expected
        hits = store.search(documents.get_embeddings().embed(["alpha"])[0], 10)
        assert {meta["chunk_id"] for meta, _ in hits} == expected
        for meta, _ in hits:
            row = local.get(meta["chunk_id"])
            assert meta["chunk_total"] == row["meta"]["chunk_total"]
            start, end = meta["span"]
            assert row["text"] == source[start:end]

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted")

    def three_chunks(*args, **kwargs):
        return [
            {"text": source[a:b], "span": [a, b]}
            for a, b in [(0, 5), (6, 10), (11, 16)]
        ]

    try:
        with monkeypatch.context() as patch:
            patch.setattr(documents, "split_with_metadata", three_chunks)
            assert upload(42) == upload(420) == 3
        other = {"420:0", "420:1", "420:2"}
        check_keys(other | {"42:0", "42:1", "42:2"})
        if failure:
            with monkeypatch.context() as patch:
                target = local if failure == "file_delete" else store
                patch.setattr(
                    target, "upsert" if failure == "upsert" else "delete", fail
                )
                with pytest.raises(RuntimeError, match="interrupted"):
                    upload(42)
            # Missing vector acknowledgements must not erase the retry keys.
            assert {"42:1", "42:2"}.issubset(local.keys())
        assert upload(42) == 1
        assert upload(42) == 1
        check_keys(other | {"42:0"})
        assert local.get("42:0")["text"] == source
    finally:
        if backend == "qdrant":
            store.client.close()

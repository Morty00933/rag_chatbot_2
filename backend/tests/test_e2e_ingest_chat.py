import io
from fastapi.testclient import TestClient
from server.main import app

client = TestClient(app)


def test_ingest_then_chat(monkeypatch, tmp_path):
    from server.api.routers import chat
    from server import db
    from unittest.mock import AsyncMock

    monkeypatch.setattr(db.settings, "DOCSTORE_PATH", str(tmp_path))
    llm = AsyncMock()
    llm.generate.return_value = "Qdrant"
    monkeypatch.setattr(chat, "get_llm", lambda: llm)
    content = (
        "# Заголовок\n\n"
        "RAG система поддерживает гибридный поиск.\n"
        "Используется векторная база Qdrant и эмбеддинги SBERT.\n\n"
        "## Подраздел\n"
        "Ответы должны ссылаться на релевантные фрагменты.\n"
    ).encode("utf-8")

    files = {"file": ("kb.md", io.BytesIO(content), "text/markdown")}
    r = client.post("/ingest", files=files)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["ok"] is True
    assert data["chunks"] > 0

    q = {
        "question": "Какой векторный движок используется?",
        "top_k": 3,
        "include_context": True,
    }
    r2 = client.post("/chat", json=q)
    assert r2.status_code == 200, r2.text
    resp = r2.json()
    assert isinstance(resp["references"], list)
    assert len(resp["references"]) > 0
    assert "Qdrant" in llm.generate.await_args.args[0]
    assert resp["references"][0]["filename"] == "kb.md"
    for ref in resp["references"]:
        assert ref["context"] in content.decode("utf-8")
        assert ref["preview"] in ref["context"]
        assert ref["context"] in llm.generate.await_args.args[0]

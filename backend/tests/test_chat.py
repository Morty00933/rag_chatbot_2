from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient

from server.api.routers import chat
from server.main import app

client = TestClient(app)


@pytest.fixture
def llm(monkeypatch, tmp_path):
    monkeypatch.setattr(chat.settings, "DOCSTORE_PATH", str(tmp_path))
    model = AsyncMock()
    model.generate.return_value = "См. [1] и [2]"
    monkeypatch.setattr(chat, "get_llm", lambda: model)
    return model


def test_sources_follow_prompt_order(monkeypatch, llm):
    for name in ("alpha", "beta"):
        data = (f"{name} " * 60).encode()
        r = client.post("/ingest", files={"file": (f"{name}.txt", data)})
        assert r.status_code == 200 and r.json()["chunks"] == 1
    monkeypatch.setattr(chat.settings, "MAX_CTX_LEN", 225)
    monkeypatch.setattr(chat, "_get_reranker", lambda: Mock(score=lambda q, c: [1, 2]))
    request = {"question": "alpha", "include_context": True}
    response = client.post("/chat", json=request)
    assert response.status_code == 200
    refs = response.json()["references"]
    assert {r["filename"] for r in refs} == {"alpha.txt", "beta.txt"}
    prompt = llm.generate.await_args.args[0]
    for number, ref in enumerate(refs, 1):
        assert ref["chunk_ord"] == 0
        assert ref["context"].startswith(ref["filename"].split(".")[0])
        assert len(ref["context"]) == 225
        assert ref["preview"] == ref["context"][:200]
        assert f'[{number}] {ref["context"]}' in prompt
    short = client.post("/chat", json={"question": "alpha", "top_k": 1})
    assert short.json()["references"] == [
        {k: v for k, v in refs[0].items() if k != "context"}
    ]


def test_top_k_limits(monkeypatch, llm):
    hits = [("one", {"text": "first"}, 0.9), ("two", {"text": "second"}, 0.8)]
    search = Mock(return_value=hits)
    monkeypatch.setattr(chat.HybridRetriever, "search", search)
    monkeypatch.setattr(chat.settings, "FINAL_K", 1)
    question = {"question": "Проверка"}
    invalid = client.post("/chat", json={**question, "top_k": -1})
    assert invalid.status_code == 422
    search.assert_not_called()
    llm.generate.assert_not_awaited()
    configured = client.post("/chat", json={**question, "top_k": 0})
    assert [r["preview"] for r in configured.json()["references"]] == ["first"]
    assert len(client.post("/chat", json=question).json()["references"]) == 2


def test_no_sources(llm):
    result = client.post("/chat", json={"question": "Есть документы?"})
    assert result.status_code == 200
    assert result.json()["references"] == []
    llm.generate.assert_not_awaited()


def test_missing_document_is_not_an_empty_search(monkeypatch, llm):
    search = Mock(return_value=[("missing", {}, 0.1)])
    monkeypatch.setattr(chat.HybridRetriever, "search", search)
    result = client.post("/chat", json={"question": "Где документ?"})
    assert result.status_code == 503
    llm.generate.assert_not_awaited()


@pytest.mark.parametrize("stage", ["search", "generate", "empty_answer"])
def test_error_not_reported_as_empty_index(stage, monkeypatch, llm):
    search = Mock(return_value=[("id", {"text": "test"}, 0.1)])
    monkeypatch.setattr(chat.HybridRetriever, "search", search)
    if stage == "search":
        search.side_effect = RuntimeError("sensitive")
    elif stage == "generate":
        llm.generate.side_effect = RuntimeError("sensitive")
    else:
        llm.generate.return_value = "   "
    result = client.post("/chat", json={"question": "Проверка"})
    assert result.status_code == (503 if stage == "search" else 502)
    assert "sensitive" not in result.text

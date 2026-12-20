import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


def _client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    monkeypatch.setenv("DOCSTORE_PATH", str(tmp_path))

    from server.core import config as core_config

    core_config.get_settings.cache_clear()
    core_config.settings = core_config.get_settings()

    from server import db

    monkeypatch.setattr(db.settings, "DOCSTORE_PATH", str(tmp_path))
    db.reset_docstore()

    from server.main import app

    return TestClient(app)


def _ingest(
    client: TestClient, filename: str, content: bytes, content_type: str = "text/plain"
):
    files = {"file": (filename, io.BytesIO(content), content_type)}
    response = client.post("/ingest", files=files)
    assert response.status_code == 200, response.text
    return response.json()


def test_document_identity_is_deterministic(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    client = _client(monkeypatch, tmp_path)

    payload_text = (
        "# Заголовок\n\n"
        "RAG система поддерживает гибридный поиск.\n"
        "Используется векторная база Qdrant и эмбеддинги SBERT.\n\n"
        "## Подраздел\n"
        "Ответы должны ссылаться на релевантные фрагменты.\n"
    )
    payload = payload_text.encode("utf-8")
    first = _ingest(client, "hello.md", payload, content_type="text/markdown")
    second = _ingest(client, "hello.md", payload, content_type="text/markdown")

    assert first["document_id"] == second["document_id"]
    assert first["document_hash"] == second["document_hash"]

    modified = _ingest(
        client,
        "hello.md",
        (payload_text + "\nНовые сведения о системе.").encode("utf-8"),
        content_type="text/markdown",
    )
    assert modified["document_hash"] != first["document_hash"]


def test_metadata_written_to_docstore(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    client = _client(monkeypatch, tmp_path)

    payload = (
        "# Руководство\n\n"
        "Документ описывает внутреннее устройство чат-бота с расширенным поиском."
        "\n\n### Функции\n- Индексация\n- Ответы со ссылками\n"
    ).encode("utf-8")
    response = _ingest(client, "knowledge.md", payload, content_type="text/markdown")

    from server import db

    store = db.get_docstore()
    chunk_ids = store.list_by_document(response["document_id"])
    assert chunk_ids, "chunks must be persisted to docstore"

    stored = store.get(chunk_ids[0])

    meta = stored["meta"]
    assert meta["document_sha256"] == response["document_hash"]
    assert meta["chunk_total"] == response["chunks"]
    assert meta["document_size"] == len(payload)
    assert meta["content_type"] == "text/markdown"


def test_original_offsets_survive_markdown_and_repeated_sentences(
    monkeypatch, tmp_path
):
    from server import db

    client = _client(monkeypatch, tmp_path)
    text = (
        "Это вступление до первого заголовка, которое должно сохраниться.\r\n\r\n"
        "# Отчёт\r\n\r\n- Пункт <номер>\r\n- Пункт &amp; второй.\r\n\r\n"
        "Приложите чеки за проживание.  Укажите даты отправления.\r\n" * 2
    )
    doc = _ingest(client, "receipt.md", text.encode(), "text/markdown")
    store = db.get_docstore()
    excerpts = []
    for chunk_id in store.list_by_document(doc["document_id"]):
        row = store.get(chunk_id)
        start, end = row["meta"]["span"]
        assert row["text"] == text[start:end]
        excerpts.append(row["text"])
    assert any("вступление" in s for s in excerpts)
    assert any("<номер>\r\n- Пункт &amp;" in s for s in excerpts)


def test_short_markdown_sections_survive_upload_and_replay(monkeypatch, tmp_path):
    from server import db

    client = _client(monkeypatch, tmp_path)
    sample = (
        "# Лимит\nЗа такси до 700 рублей.\n\n"
        "# Доставка\nОтчёт оформите не позднее пяти рабочих дней после получения заказа."
        "\n\n# Телефон\n123"
    )
    doc = _ingest(client, "limits.md", sample.encode(), "text/markdown")
    assert _ingest(client, "limits.md", sample.encode(), "text/markdown") == doc
    store = db.get_docstore()
    assert doc["chunks"] == len(store.list_by_document(doc["document_id"])) == 3
    rows = [store.get(f"{doc['document_id']}:{i}") for i in range(3)]
    assert [row["text"] for row in rows] == sample.split("\n\n")
    assert [row["meta"]["heading"] for row in rows] == ["Лимит", "Доставка", "Телефон"]
    for row in rows:
        start, end = row["meta"]["span"]
        assert row["text"] == sample[start:end]


@pytest.mark.parametrize(
    "source,limit",
    [
        ("Лимит 42 рубля\n" * 1000, 800),
        ("Привет🚀汉字" * 200, 21),
        ("# Адрес\r\n" + "- город\r\n" * 80 + "- <|endoftext|>", 12),
        ("  Одна строка.\n\n\n\n   Ещё строка." * 45, 15),
        ("Документ. " + " " * 7500 + "После разрыва.", 15),
        ("A" * 10000, 25),
    ],
    ids=["report", "unicode", "list", "newlines", "spaces", "long-word"],
)
def test_token_limit_preserves_every_word_in_order(source, limit):
    from server.services.chunking import _encode, split_with_metadata

    rows = split_with_metadata(source, strip_html=False, chunk_size=limit, overlap=0)
    assert len(rows) > 1
    cursor = 0
    for row in rows:
        start, end = row["span"]
        assert cursor <= start < end
        assert not source[cursor:start].strip()
        assert source[start:end] == row["text"]
        assert 0 < len(_encode(row["text"])) <= limit
        cursor = end
    assert not source[cursor:].strip()


@pytest.mark.parametrize(
    "text,limit",
    [
        (Path(__file__).read_text(encoding="utf-8"), 64),
        ("A one.\n\n" + " " * 150 + "B two.\n\nC three.", 6),
        ("A one.\n\nB two.\n\n" + " " * 150 + "C three.", 6),
    ],
    ids=["code", "gap-before-overlap", "gap-after-overlap"],
)
def test_overlapping_quotes_advance_in_source_order(text, limit):
    from server.services.chunking import _encode, split_with_metadata

    rows = split_with_metadata(text, strip_html=False, chunk_size=limit)
    assert len(rows) > 1
    prev_start, cursor = -1, 0
    for row in rows:
        start, end = row["span"]
        assert start > prev_start and end > cursor and not text[cursor:start].strip()
        assert row["text"] == text[start:end]
        assert len(_encode(row["text"])) <= limit
        prev_start, cursor = start, end
    assert not text[cursor:].strip()


@pytest.mark.parametrize("size,overlap", [(0, 0), (5, -1)])
def test_invalid_chunk_parameters(size, overlap):
    from server.services.chunking import split_with_metadata

    with pytest.raises(ValueError):
        split_with_metadata("Test text", chunk_size=size, overlap=overlap)

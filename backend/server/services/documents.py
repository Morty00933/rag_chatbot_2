from typing import Dict, List, Tuple

from .embeddings import get_embeddings, HashEmbeddings
from ..core.config import settings
from .vectorstore import get_vectorstore, QdrantVS
from .indexing import Indexer, _to_point_id
from .chunking import split_with_metadata
from ..db import get_docstore


class EmptyDocument(ValueError):
    pass


def index_document(
    document_id: int,
    filename: str,
    text: str,
    document_hash: str,
    document_size: int,
    content_type: str,
    *,
    shared: bool = False,
) -> int:
    rich_chunks = split_with_metadata(
        text=text,
        filename=filename,
        document_id=document_id,
        chunk_size=800,
        overlap=120,
        # A citation must match the uploaded text, including its line breaks.
        strip_html=False,
        markdown_aware=True,
    )
    if not rich_chunks:
        raise EmptyDocument("No chunks produced")

    store = get_vectorstore()
    if shared and not isinstance(store, QdrantVS):
        raise RuntimeError("A shared Qdrant store is required")
    embed = get_embeddings()
    if (
        shared
        and settings.EMBED_PROVIDER == "sbert"
        and isinstance(embed, HashEmbeddings)
    ):
        raise RuntimeError("Embedding model unavailable")
    chunks: List[str] = []
    metas: List[Dict[str, object]] = []
    items_for_store: List[Tuple[str, Dict[str, object]]] = []

    chunk_total = len(rich_chunks)

    for idx, rc in enumerate(rich_chunks):
        cid = f"{document_id}:{idx}"
        meta = {
            "chunk_id": cid,
            "chunk_index": idx,
            "filename": filename,
            "document_id": document_id,
            "document_sha256": document_hash,
            "document_size": document_size,
            "chunk_total": chunk_total,
            "content_type": content_type,
            "heading": rc.get("heading", ""),
            "level": rc.get("level", "0"),
            "span": rc.get("span", [0, 0]),
        }
        metas.append(meta)
        chunks.append(rc["text"])
        items_for_store.append((cid, {"meta": meta, "text": rc["text"]}))

    docstore = get_docstore()
    previous = set(docstore.list_by_document(document_id))
    obsolete = previous.difference(cid for cid, _ in items_for_store)

    # Keep the original text available before the corresponding point is searchable.
    docstore.bulk_put(items_for_store)
    count = Indexer(embed, store).upsert_chunks(chunks, metas)
    if obsolete:
        # A different tokenizer may yield fewer chunks. Keep local IDs until
        # the vector store confirms deletion so a failed replay can be retried.
        store.delete([_to_point_id(cid) for cid in obsolete])
        for cid in obsolete:
            docstore.delete(cid)
    return count

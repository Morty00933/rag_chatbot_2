from __future__ import annotations
import html
import re
from typing import Any, Dict, Iterator, List, Optional, Tuple

try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")

    def _encode(txt: str) -> List[int]:
        return _ENC.encode_ordinary(txt)

    def _decode(tokens: List[int]) -> str:
        return _ENC.decode(tokens)

except Exception:
    _WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

    def _encode(txt: str) -> List[int]:
        return [abs(hash(t)) % (2**20) for t in _WORD_RE.findall(txt)]

    def _decode(tokens: List[int]) -> str:
        raise RuntimeError("Fallback tokenizer cannot decode tokens back to text")


_CODE_BLOCK_RE = re.compile(r"```.*?```", flags=re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
MULTI_NL_RE = re.compile(r"\n{3,}")
NBSP_RE = re.compile(r"\xa0")


def _strip_html(text: str) -> str:
    text = html.unescape(text)
    text = _TAG_RE.sub("", text)
    return text


def _normalize_ws(text: str) -> str:
    text = NBSP_RE.sub(" ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = MULTI_NL_RE.sub("\n\n", text)
    return text.strip()


_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_MD_LIST_RE = re.compile(r"^(\s*[-*+]\s+|\s*\d+\.\s+)", re.MULTILINE)


def _split_markdown_sections(
    text: str,
) -> List[Tuple[str, Tuple[int, int], Dict[str, str]]]:
    placeholders: List[Tuple[Tuple[int, int], str]] = []

    def _placehold(m: re.Match[str]) -> str:
        start, end = m.span()
        placeholders.append(((start, end), m.group(0)))
        return "\ue000" * (end - start)

    masked = _CODE_BLOCK_RE.sub(_placehold, text)
    heads = list(_MD_HEADING_RE.finditer(masked))
    if not heads:
        return [(text, (0, len(text)), {"heading": "", "level": "0"})]

    sections: List[Tuple[int, int, str, str]] = []
    for i, h in enumerate(heads):
        start = h.start()
        level = str(len(h.group(1)))
        heading = h.group(2).strip()
        end = heads[i + 1].start() if i + 1 < len(heads) else len(masked)
        sections.append((start, end, heading, level))

    result: List[Tuple[str, Tuple[int, int], Dict[str, str]]] = []
    if heads[0].start():
        prefix = text[: heads[0].start()]
        result.append((prefix, (0, len(prefix)), {"heading": "", "level": "0"}))
    for start, end, heading, level in sections:
        seg = text[start:end]
        result.append((seg, (start, end), {"heading": heading, "level": level}))
    return result


_SENT_END_RE = re.compile(r"(?<!\b[A-ZА-ЯЁ]\.)(?<=[\.\!\?])\s+(?=[A-ZА-ЯЁ])")


def _split_paragraphs(text: str) -> List[Tuple[str, Tuple[int, int]]]:
    parts: List[Tuple[str, Tuple[int, int]]] = []
    start = 0
    for boundary in re.finditer(r"(?:\r?\n){2,}", text):
        parts.append((text[start : boundary.start()], (start, boundary.start())))
        start = boundary.end()
    parts.append((text[start:], (start, len(text))))
    return [p for p in parts if p[0].strip()]


def _split_sentences(block: str) -> List[str]:
    block = block.strip()
    if not block:
        return []
    if not re.search(r"[A-ZА-ЯЁ]", block):
        return re.split(r"(?<=[\.\!\?\;])\s+", block)
    return _SENT_END_RE.split(block)


def _pack_by_tokens(
    source: str, frags: List[str], chunk_size: int, overlap: int
) -> List[Tuple[int, int]]:
    """Pack by token cost, but slice from the source to keep the delimiters."""
    chunks: List[Tuple[int, int]] = []
    start = end = last_start = size = last_size = 0
    for frag in frags:
        if not frag:
            continue
        pos = source.index(frag, end)
        # Do not tokenize a multi-megabyte line as one word. Long candidates
        # are split into bounded windows below, including their separators.
        cost = len(_encode(frag)) if len(frag) <= chunk_size * 4 else chunk_size + 1
        if size and size + cost > chunk_size:
            chunks.append((start, end))
            if last_size <= overlap and last_size + cost <= chunk_size:
                start, size = last_start, last_size
            else:
                size = 0
        if not size:
            start = pos
        end = pos + len(frag)
        last_start, last_size = pos, cost
        size += cost
    if end > start:
        chunks.append((start, end))
    spans: List[Tuple[int, int]] = []
    for start, end in chunks:
        # Keep the optional repeated sentence only when both chunks fit it.
        # A long separator may have split the preceding chunk mid-sentence.
        if (
            spans
            and start < spans[-1][1]
            and (
                start <= spans[-1][0]
                or end - start > 4 * chunk_size
                or len(_encode(source[start:end])) > chunk_size
            )
        ):
            start = spans[-1][1]
        spans.extend(_bounded_spans(source, start, end, chunk_size))
    return spans


def _bounded_spans(
    source: str, start: int, end: int, limit: int
) -> Iterator[Tuple[int, int]]:
    """Check actual source slices. Delimiters can consume tokens too."""
    while start < end:
        while start < end and source[start].isspace():
            start += 1
        if start == end:
            break

        stop = min(end, start + 4 * limit)
        if len(_encode(source[start:stop])) > limit:
            # Search only within this window and only at Unicode boundaries.
            # A BPE token can end in the middle of a UTF-8 character.
            low, high = start, stop
            while low + 1 < high:
                mid = (low + high) // 2
                if len(_encode(source[start:mid])) <= limit:
                    low = mid
                else:
                    high = mid
            stop = low
            if stop == start:
                raise ValueError("chunk_size cannot fit a single character")

        if stop < end and not source[stop].isspace():
            # Prefer a complete word without creating a tiny leading chunk.
            for pos in range(stop - 1, (start + stop) // 2, -1):
                if source[pos].isspace():
                    stop = pos
                    break
        # Re-check after trimming: tokenization of a prefix may change.
        while stop > start and (
            source[stop - 1].isspace() or len(_encode(source[start:stop])) > limit
        ):
            stop -= 1
        if stop == start:
            raise ValueError("chunk_size cannot fit a single character")
        yield start, stop
        start = stop


def split_with_metadata(
    text: str,
    filename: Optional[str] = None,
    document_id: Optional[int] = None,
    chunk_size: int = 800,
    overlap: int = 120,
    strip_html: bool = True,
    markdown_aware: bool = True,
) -> List[Dict[str, Any]]:
    if not text or not isinstance(text, str):
        return []

    if chunk_size < 1 or overlap < 0:
        raise ValueError("chunk_size must be positive and overlap non-negative")
    if strip_html:
        text = _strip_html(text)
        text = _normalize_ws(text)

    sections: List[Tuple[str, Tuple[int, int], Dict[str, str]]]
    sections = (
        _split_markdown_sections(text)
        if markdown_aware
        else [(text, (0, len(text)), {"heading": "", "level": "0"})]
    )

    all_chunks: List[Dict[str, Any]] = []
    for section_text, (s_start, _), meta in sections:
        paras = _split_paragraphs(section_text)
        sentences: List[str] = []
        for para, _ in paras:
            p = para.strip()
            if not p:
                continue
            if _MD_LIST_RE.search(p):
                for line in p.splitlines():
                    line = line.strip()
                    if line:
                        sentences.append(line)
            else:
                sentences.extend(_split_sentences(p))

        for start, end in _pack_by_tokens(section_text, sentences, chunk_size, overlap):
            all_chunks.append(
                {
                    "text": section_text[start:end],
                    "heading": meta.get("heading", ""),
                    "level": meta.get("level", "0"),
                    "span": [s_start + start, s_start + end],
                    "filename": filename or "",
                    "document_id": (
                        int(document_id) if document_id is not None else None
                    ),
                }
            )

    return all_chunks


def split_text(
    text: str,
    chunk_size: int = 800,
    overlap: int = 120,
    strip_html: bool = True,
    markdown_aware: bool = True,
) -> List[str]:
    out = split_with_metadata(
        text=text,
        filename=None,
        document_id=None,
        chunk_size=chunk_size,
        overlap=overlap,
        strip_html=strip_html,
        markdown_aware=markdown_aware,
    )
    return [c["text"] for c in out]

"""Lightweight CPU-only external text store and compressed snippet retriever."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


_TOKEN_RE = re.compile(r"[\w_]+", re.UNICODE)


def _tokenize(text: str) -> List[str]:
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text) if len(m.group(0)) > 1]


@dataclass
class DocEntry:
    doc_id: str
    text: str
    tags: List[str] = field(default_factory=list)


class LocalTextIndex:
    """Simple inverted-term retriever with strict character budget for context injection."""

    def __init__(self) -> None:
        self._docs: Dict[str, DocEntry] = {}
        self._tf: Dict[str, Dict[str, int]] = {}

    def add_document(self, doc_id: str, text: str, tags: List[str] | None = None) -> None:
        entry = DocEntry(doc_id=doc_id, text=text, tags=list(tags or []))
        self._docs[doc_id] = entry
        counts: Dict[str, int] = {}
        combined = text + " " + " ".join(entry.tags)
        for tok in _tokenize(combined):
            counts[tok] = counts.get(tok, 0) + 1
        self._tf[doc_id] = counts

    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, float, str]]:
        if top_k <= 0:
            return []
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        scored: List[Tuple[str, float, str]] = []
        for doc_id, counts in self._tf.items():
            score = float(sum(counts.get(tok, 0) for tok in q_tokens))
            if score > 0.0:
                scored.append((doc_id, score, self._docs[doc_id].text))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def retrieve_compressed(self, query: str, max_chars: int = 600, top_k: int = 3) -> str:
        """Returns compact matched snippets within a strict character budget."""
        if max_chars <= 0:
            return ""
        hits = self.search(query, top_k=top_k)
        chunks: List[str] = []
        used = 0

        for doc_id, score, text in hits:
            clean = " ".join(text.split())
            prefix = f"[{doc_id}|{score:.0f}] "
            avail = max_chars - used - len(prefix)
            if avail <= 10:
                break
            snippet = clean[:avail]
            chunks.append(prefix + snippet)
            used += len(prefix) + len(snippet) + 1

        return "\n".join(chunks)

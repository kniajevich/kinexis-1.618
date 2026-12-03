"""Compact binary snapshot serialization for packed weights, state, and local index."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, List, Optional, Tuple

from .memory_store import LocalTextIndex
from .packing import PackedTernaryMatrix
from .state import LinearStateCore

MAGIC = b"KNX1"


def _extract_docs(index: Optional[LocalTextIndex]) -> List[dict[str, Any]]:
    if index is None:
        return []
    raw_docs = getattr(index, "docs", None)
    if raw_docs is None:
        raw_docs = getattr(index, "_docs", None)
    if raw_docs is None:
        return []

    iterable = list(raw_docs.values()) if isinstance(raw_docs, dict) else list(raw_docs)
    out: List[dict[str, Any]] = []
    for item in iterable:
        if isinstance(item, dict):
            out.append({
                "doc_id": str(item.get("doc_id", item.get("id", ""))),
                "text": str(item.get("text", item.get("content", ""))),
                "tags": [str(t) for t in item.get("tags", [])],
            })
        else:
            doc_id = getattr(item, "doc_id", getattr(item, "id", ""))
            text = getattr(item, "text", getattr(item, "content", ""))
            tags = getattr(item, "tags", []) or []
            out.append({
                "doc_id": str(doc_id),
                "text": str(text),
                "tags": [str(t) for t in tags],
            })
    return out


def save_snapshot(
    path: str | Path,
    packed_weights: PackedTernaryMatrix,
    state_core: LinearStateCore,
    index: Optional[LocalTextIndex] = None,
) -> int:
    """Serializes packed weights, linear state vector, and optional index into a binary file."""
    meta = {
        "rows": packed_weights.rows,
        "cols": packed_weights.cols,
        "scale": packed_weights.scale,
        "state_dim": state_core.dim,
        "use_ttt": state_core.use_ttt,
        "state": list(state_core.state),
        "docs": _extract_docs(index),
    }
    meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    blob = (
        MAGIC
        + struct.pack("<II", len(meta_bytes), len(packed_weights.data))
        + meta_bytes
        + packed_weights.data
    )
    target = Path(path)
    target.write_bytes(blob)
    return len(blob)


def load_snapshot(
    path: str | Path,
) -> Tuple[PackedTernaryMatrix, LinearStateCore, LocalTextIndex]:
    """Restores packed weights, linear state core, and local text index from a snapshot."""
    raw = Path(path).read_bytes()
    if len(raw) < 12 or raw[:4] != MAGIC:
        raise ValueError("invalid Kinexis snapshot header")

    meta_len, weights_len = struct.unpack("<II", raw[4:12])
    if len(raw) != 12 + meta_len + weights_len:
        raise ValueError("corrupted Kinexis snapshot length")

    try:
        meta = json.loads(raw[12 : 12 + meta_len].decode("utf-8"))
        weights_data = raw[12 + meta_len :]
        packed = PackedTernaryMatrix(
            rows=int(meta["rows"]),
            cols=int(meta["cols"]),
            scale=float(meta["scale"]),
            data=weights_data,
        )
        core = LinearStateCore(dim=int(meta["state_dim"]), use_ttt=bool(meta.get("use_ttt", False)))
        loaded_state: List[float] = [float(v) for v in meta["state"]]
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError("corrupted Kinexis snapshot metadata") from exc
    if len(loaded_state) != core.dim:
        raise ValueError("corrupted Kinexis snapshot state length")
    core.state = loaded_state

    idx = LocalTextIndex()
    for doc in meta.get("docs", []):
        idx.add_document(
            doc_id=str(doc["doc_id"]),
            text=str(doc["text"]),
            tags=[str(t) for t in doc.get("tags", [])],
        )

    return packed, core, idx

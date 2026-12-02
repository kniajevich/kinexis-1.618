"""Compact binary snapshot serialization for packed weights, state, and local index."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import List, Optional, Tuple

from .memory_store import LocalTextIndex
from .packing import PackedTernaryMatrix
from .state import LinearStateCore

MAGIC = b"KNX1"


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
        "docs": [
            {"doc_id": d.doc_id, "text": d.text, "tags": list(d.tags)}
            for d in (index.docs if index is not None else [])
        ],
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

    meta = json.loads(raw[12 : 12 + meta_len].decode("utf-8"))
    weights_data = raw[12 + meta_len :]

    packed = PackedTernaryMatrix(
        rows=int(meta["rows"]),
        cols=int(meta["cols"]),
        scale=float(meta["scale"]),
        data=weights_data,
    )

    core = LinearStateCore(dim=int(meta["state_dim"]), use_ttt=bool(meta["use_ttt"]))
    loaded_state: List[float] = [float(v) for v in meta["state"]]
    if len(loaded_state) == core.dim:
        core.state = loaded_state

    idx = LocalTextIndex()
    for doc in meta.get("docs", []):
        idx.add_document(
            doc_id=str(doc["doc_id"]),
            text=str(doc["text"]),
            tags=[str(t) for t in doc.get("tags", [])],
        )

    return packed, core, idx

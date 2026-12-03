"""Compact byte packing (4 ternary weights per byte = 2 bits/weight) for Kinexis 1.618."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class PackedTernaryMatrix:
    rows: int
    cols: int
    scale: float
    data: bytes

    @property
    def packed_bytes(self) -> int:
        return len(self.data)

    @property
    def fp32_equivalent_bytes(self) -> int:
        return self.rows * self.cols * 4

    @property
    def compression_vs_fp32(self) -> float:
        if self.packed_bytes == 0:
            return 0.0
        return self.fp32_equivalent_bytes / self.packed_bytes


def _encode_trit(val: int) -> int:
    if val == 0:
        return 0b00
    if val == 1:
        return 0b01
    if val == -1:
        return 0b10
    raise ValueError(f"invalid ternary value: {val} (expected -1, 0, or 1)")


def _decode_trit(code: int) -> int:
    if code == 0b00:
        return 0
    if code == 0b01:
        return 1
    if code == 0b10:
        return -1
    raise ValueError(f"invalid packed trit code: {code}")


def pack_ternary_matrix(weights_t: List[List[int]], scale: float) -> PackedTernaryMatrix:
    """Packs a 2D {-1, 0, +1} matrix into bytes (up to 4 values per byte)."""
    rows = len(weights_t)
    cols = len(weights_t[0]) if rows > 0 else 0
    for r in weights_t:
        if len(r) != cols:
            raise ValueError("ragged ternary matrix is not supported")

    flat_trits = [_encode_trit(v) for row in weights_t for v in row]
    out = bytearray()

    for idx in range(0, len(flat_trits), 4):
        byte_val = 0
        for lane in range(4):
            pos = idx + lane
            trit_code = flat_trits[pos] if pos < len(flat_trits) else 0
            byte_val |= trit_code << (lane * 2)
        out.append(byte_val)

    return PackedTernaryMatrix(rows=rows, cols=cols, scale=scale, data=bytes(out))


def unpack_ternary_matrix(packed: PackedTernaryMatrix) -> List[List[int]]:
    """Unpacks a PackedTernaryMatrix back into a 2D list of {-1, 0, +1}."""
    if packed.rows < 0 or packed.cols < 0:
        raise ValueError("rows and cols must be non-negative")
    total = packed.rows * packed.cols
    expected_bytes = (total + 3) // 4
    if len(packed.data) < expected_bytes:
        raise ValueError("truncated packed ternary data")
    if total == 0:
        return [[] for _ in range(packed.rows)]

    flat: List[int] = []
    for b in packed.data:
        for lane in range(4):
            if len(flat) < total:
                code = (b >> (lane * 2)) & 0b11
                flat.append(_decode_trit(code))

    return [flat[r * packed.cols : (r + 1) * packed.cols] for r in range(packed.rows)]

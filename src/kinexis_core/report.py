"""Aggregated report builder combining packing, scaling, golden search, and verification metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict

from .experiments import (
    ScalingComparison,
    VerificationGainReport,
    compare_sequence_scaling,
    evaluate_verification_gain,
)
from .golden_search import GoldenSearchResult, golden_section_minimize
from .packing import PackedTernaryMatrix, pack_ternary_matrix
from .ternary import quantize_ternary_matrix


@dataclass
class KinexisReport:
    packed_bytes: int
    fp32_equivalent_bytes: int
    compression_vs_fp32: float
    scaling: ScalingComparison
    golden_search: GoldenSearchResult
    verification_gain: VerificationGainReport

    def to_dict(self) -> Dict[str, Any]:
        return {
            "packed_bytes": self.packed_bytes,
            "fp32_equivalent_bytes": self.fp32_equivalent_bytes,
            "compression_vs_fp32": round(self.compression_vs_fp32, 2),
            "scaling": asdict(self.scaling),
            "golden_search": asdict(self.golden_search),
            "verification_gain": asdict(self.verification_gain),
        }

    def to_markdown(self) -> str:
        d = self.to_dict()
        sc = d["scaling"]
        gs = d["golden_search"]
        vg = d["verification_gain"]
        return (
            "# Kinexis 1.618 Benchmark Report\n\n"
            f"- **Packed Weights:** {d['packed_bytes']} B vs {d['fp32_equivalent_bytes']} B FP32 "
            f"({d['compression_vs_fp32']}x compression)\n"
            f"- **Sequence Scaling (T={sc['seq_len']}, D={sc['dim']}):** "
            f"linear_ops={sc['linear_ops']} vs quadratic_ops={sc['quadratic_ops']}\n"
            f"- **Golden Search:** best_x={gs['best_x']:.4f}, evals={gs['evals']}\n"
            f"- **Verification Precision:** raw={vg['raw_pass_rate']:.2f} -> "
            f"verified={vg['verified_pass_rate']:.2f} (rejected={vg['rejected_count']})\n"
        )


def build_kinexis_report(seq_len: int = 64, dim: int = 8) -> KinexisReport:
    n = max(1, seq_len)
    d = max(1, dim)
    weights = [
        [0.9 if (i + j) % 3 == 0 else (-0.8 if (i * 3 + j) % 5 == 0 else 0.02) for j in range(d)]
        for i in range(d)
    ]
    q_w, scale = quantize_ternary_matrix(weights)
    packed: PackedTernaryMatrix = pack_ternary_matrix(q_w, scale)

    scaling = compare_sequence_scaling(seq_len=n, dim=d)
    golden = golden_section_minimize(lambda x: (x - 0.618) ** 2, low=0.0, high=1.5, tol=1e-3, max_iters=40)

    candidates = list(range(1, 13))
    ver_gain = evaluate_verification_gain(
        candidates=candidates,
        verifier_fn=lambda x: x % 2 == 0 and x <= 10,
        ground_truth_fn=lambda x: x % 2 == 0,
    )

    return KinexisReport(
        packed_bytes=packed.packed_bytes,
        fp32_equivalent_bytes=packed.fp32_equivalent_bytes,
        compression_vs_fp32=packed.compression_vs_fp32,
        scaling=scaling,
        golden_search=golden,
        verification_gain=ver_gain,
    )

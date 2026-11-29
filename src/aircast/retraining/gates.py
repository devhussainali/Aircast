"""Gates a retrained candidate must pass before it may serve.

1. **Data gate**: the new raw data passes the same validation as the original dataset.
2. **Absolute gate**: on the held-out recent window it beats persistence by the configured
   margin, produces only finite, non-negative forecasts, and keeps event recall.
3. **Relative gate**: compared with the champion on the SAME window (``registry.decide_promotion``):
   at least 2% lower MAE, no event-recall drop, and no station more than 10% worse.
4. **Serving gate**: the registered model, loaded the way the API loads it, reproduces the
   in-memory candidate's "golden" predictions.

Gates 1-2 failing -> rejected, not registered. Gate 4 failing -> registered version is marked
rejected. Gate 3 failing -> stays ``challenger``; the champion keeps serving.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from aircast.config import RetrainGateConfig


@dataclass
class GateResult:
    name: str
    passed: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "reasons": self.reasons}


def data_gate(report_passed: bool, summary: str) -> GateResult:
    return GateResult("data", report_passed, [summary])


def absolute_gate(
    predictions: np.ndarray,
    metrics: dict[str, Any],
    persistence: dict[str, Any],
    cfg: RetrainGateConfig,
) -> GateResult:
    reasons: list[str] = []
    ok = True
    p = np.asarray(predictions, dtype="float64")
    if metrics["n"] < cfg.min_eval_rows:
        ok = False
        reasons.append(f"only {metrics['n']} evaluation rows (< {cfg.min_eval_rows})")
    if not np.isfinite(p).all():
        ok = False
        reasons.append("non-finite predictions")
    if (p < 0).any():
        ok = False
        reasons.append(f"{int((p < 0).sum())} negative predictions")
    skill = metrics["skill_vs_persistence"]
    if skill < cfg.min_skill_vs_persistence:
        ok = False
        reasons.append(f"skill vs persistence {skill:.3f} < {cfg.min_skill_vs_persistence:.3f}")
    else:
        reasons.append(f"skill vs persistence {skill:.3f} >= {cfg.min_skill_vs_persistence:.3f}")
    min_recall = cfg.min_event_recall_vs_persistence * persistence["event_recall"]
    if metrics["event_recall"] < min_recall:
        ok = False
        reasons.append(f"event recall {metrics['event_recall']:.3f} < {min_recall:.3f}")
    return GateResult("absolute", ok, reasons)


def serving_gate(loaded: np.ndarray, expected: np.ndarray, rtol: float) -> GateResult:
    a, b = np.asarray(loaded, dtype="float64"), np.asarray(expected, dtype="float64")
    if a.shape != b.shape:
        return GateResult("serving", False, [f"shape mismatch {a.shape} vs {b.shape}"])
    ok = bool(np.allclose(a, b, rtol=rtol, atol=1e-9))
    worst = float(np.max(np.abs(a - b))) if a.size else 0.0
    return GateResult("serving", ok, [f"{a.size} golden rows, max abs diff {worst:.3g}"])

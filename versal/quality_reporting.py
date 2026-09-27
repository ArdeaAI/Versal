"""
Human-readable names and definition status for recorded contract quality.
"""

import math
from typing import Any

QUALITY_NAMES = {1: "binary_macro_f1", 2: "multilabel_micro_f1", 3: "balanced_accuracy", 4: "exact_match", 5: "baseline_relative_quality"}
QUALITY_STATUSES = {0: "defined", 1: "insufficient_coverage", 2: "non_discriminating_baseline", 3: "undefined_evidence"}


def quality_evidence(metrics: dict[str, Any], split: str, metric: str | None = None) -> dict[str, Any]:
    """
    Describe recorded evidence without guessing a missing historical scoring family.
    """
    metric = metric or f"{split}_quality"
    if metric.endswith("_task_appropriate"):
        prefix = metric.removesuffix("task_appropriate")
        metric = prefix + ("task_exact" if prefix + "task_exact" in metrics else "accuracy")
    value = metrics.get(metric)
    value = float(value) if value is not None and math.isfinite(float(value)) else None
    is_quality = metric.endswith("_quality")
    kind = int(metrics.get(f"{split}_score_stat_kind", 0))
    status = QUALITY_STATUSES.get(int(metrics.get(f"{split}_quality_status", 3)), "undefined_evidence") if is_quality else "defined"
    defined = value is not None and (bool(metrics.get(f"{split}_quality_defined", False)) if is_quality else True)
    if value is None:
        status = "not_evaluated"
    baseline = metrics.get(f"{split}_baseline_quality") if is_quality else None
    if is_quality and kind == 5 and defined:
        baseline = 0.0
    baseline_defined = defined and (kind == 5 or bool(metrics.get(f"{split}_baseline_quality_defined", False)))
    return {
        "metric": metric,
        "name": QUALITY_NAMES.get(kind, "unspecified_contract_quality") if is_quality else metric,
        "value": value,
        "defined": defined,
        "status": status,
        "baseline": baseline if baseline_defined else None,
        "gain_over_baseline": value - float(baseline) if defined and baseline_defined and baseline is not None and value is not None else None,
        "policy_version": metrics.get("scoring_policy_version"),
    }

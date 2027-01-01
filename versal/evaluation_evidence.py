"""
Execution evidence is separate from score magnitude and statistical coverage.
"""

import math
from collections.abc import Mapping
from typing import Any


def evaluation_valid(metrics: Mapping[str, Any]) -> bool:
    """
    Require finite evaluated support evidence, including legacy metric records.

    Undefined quality from incomplete class coverage or a constant target is still
    provisional search evidence. Invalid predictions and unfinished work are not.
    """
    if "support_evaluation_valid" in metrics and not metrics["support_evaluation_valid"]:
        return False
    if any(metrics.get(key, 0) for key in ("decode_failed", "evaluation_failed", "resource_declined")):
        return False
    if any(value for key, value in metrics.items() if key.startswith("deadline_")):
        return False
    if any(metrics.get(f"support_score_stat_{key}", 0) for key in ("invalid_prediction", "invalid_target")):
        return False
    if "support_score_stat_valid" in metrics and metrics["support_score_stat_valid"] <= 0:
        return False
    if "support_loss" in metrics and not math.isfinite(metrics["support_loss"]):
        return False
    evidence = [metrics[key] for key in ("support_quality", "support_accuracy", "support_task_exact", "mean_sample_accuracy") if key in metrics]
    if not evidence:
        evidence = [metrics[key] for key in ("query_quality", "query_accuracy", "query_task_exact") if key in metrics]
    return bool(evidence) and all(math.isfinite(value) for value in evidence)


def fitness_order(item: Any) -> tuple[bool, float]:
    """
    Never let a finite failure sentinel beat a valid negative fitness.
    """
    valid = evaluation_valid(item.metrics) and math.isfinite(item.fitness)
    return valid, item.fitness if valid else -math.inf

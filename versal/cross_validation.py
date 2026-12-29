"""
Bounded support-only validation for task-solution admission.

Fit each fold without its held-out support group, then pool predictions across all
support rows under the contract scorer. Real query examples never enter these folds.
"""

from __future__ import annotations

import hashlib
import math
import random
import time
from array import array
from dataclasses import dataclass, replace
from typing import Any, Callable

import torch

from versal.dataset.icarus import Axis, Task, ValueType
from versal.evolution.composition import CompositionGenome
from versal.evolution.genome import Genome


@dataclass(frozen=True, slots=True)
class CrossValidationConfig:
    enabled: bool = False
    max_folds: int = 5
    min_folds: int = 2
    pass_fraction: float = 0.5
    reserve_fraction: float = 0.15
    reserve_min_seconds: float = 5.0
    reserve_max_seconds: float = 60.0
    seed: int = 0
    policy_version: int = 2
    scoped_acceptance: bool = False
    baseline_margin: float = 0.005

    @classmethod
    def from_table(cls, table: dict[str, Any] | None, *, seed: int = 0) -> "CrossValidationConfig":
        values = table or {}
        config = cls(
            enabled=bool(values.get("enabled", False)),
            max_folds=max(1, int(values.get("max_folds", 5))),
            min_folds=max(1, int(values.get("min_folds", 2))),
            pass_fraction=float(values.get("pass_fraction", 0.5)),
            reserve_fraction=max(0.0, float(values.get("reserve_fraction", 0.15))),
            reserve_min_seconds=max(0.0, float(values.get("reserve_min_seconds", 5.0))),
            reserve_max_seconds=max(0.0, float(values.get("reserve_max_seconds", 60.0))),
            seed=int(values.get("seed", seed)),
            policy_version=int(values.get("policy_version", 2)),
            scoped_acceptance=bool(values.get("scoped_acceptance", False)),
            baseline_margin=float(values.get("baseline_margin", 0.005)),
        )
        if not 0.0 <= config.pass_fraction < 1.0:
            raise ValueError("[orchestrator.cross_validation] pass_fraction must be in [0, 1)")
        if config.reserve_max_seconds < config.reserve_min_seconds:
            raise ValueError("cross-validation reserve_max_seconds must be >= reserve_min_seconds")
        return config

    def reserve_seconds(self, available_seconds: float | None) -> float:
        if not self.enabled or available_seconds is None:
            return 0.0
        wanted = available_seconds * self.reserve_fraction
        return min(available_seconds, self.reserve_max_seconds, max(self.reserve_min_seconds, wanted))


@dataclass(frozen=True, slots=True)
class CrossValidationResult:
    status: str  # disabled | exhaustive | not_applicable | passed | failed | inconclusive
    folds_planned: int = 0
    folds_completed: int = 0
    folds_passed: int = 0
    seconds: float = 0.0
    quality: float = 0.0
    quality_defined: bool = False
    baseline_quality: float | None = None
    acceptance_scope: str = "full_contract"
    observed_labels: tuple[int, ...] = ()
    policy_version: int = 2

    @property
    def admits(self) -> bool:
        return self.status in {"disabled", "exhaustive", "not_applicable", "passed"}

    def metrics(self) -> dict[str, float]:
        return {
            "cv_folds_planned": float(self.folds_planned),
            "cv_folds_completed": float(self.folds_completed),
            "cv_folds_passed": float(self.folds_passed),
            "cv_pass_fraction": self.folds_passed / max(1, self.folds_completed),
            "cv_seconds": self.seconds,
            "cv_quality": self.quality,
            "cv_quality_defined": float(self.quality_defined),
            "validation_policy_version": float(self.policy_version),
            **({"cv_baseline_quality": self.baseline_quality, "cv_gain_over_baseline": self.quality - self.baseline_quality} if self.baseline_quality is not None else {}),
            "cv_acceptance_scoped": float(self.acceptance_scope == "observed_labels"),
            **{f"cv_observed_label_{label}": 1.0 for label in self.observed_labels},
        }


FoldEvaluator = Callable[[Task, int, float | None], dict[str, float]]


def complete_boolean_support(task: Task) -> bool:
    """
    Recognize a complete finite input domain without reading query examples.

    This is deliberately conservative: fixed-shape Boolean maps only, with no masks,
    nonfinite values, or contradictory labels. Cardinality is bounded by the observed
    row count before computing the size of the domain.
    """
    if not task.support:
        return False
    first_input, first_target = task.support[0]
    # Spatial/temporal axes admit other resolutions or lengths. Enumerating one observed
    # shape does not exhaust those domains, even when every value is Boolean.
    if any(axis not in {Axis.CHANNEL, Axis.EXTRA} for axis in first_input.axes):
        return False
    width = first_input.data.numel()
    if width <= 0 or width >= len(task.support).bit_length():
        return False
    seen: dict[tuple[int, ...], torch.Tensor] = {}
    for inputs, target in task.support:
        if (
            inputs.value_type is not ValueType.BINARY
            or inputs.mask is not None
            or target.mask is not None
            or inputs.data.shape != first_input.data.shape
            or inputs.axes != first_input.axes
            or inputs.n_classes != first_input.n_classes
            or inputs.value_range != first_input.value_range
            or target.data.shape != first_target.data.shape
            or target.value_type != first_target.value_type
            or target.axes != first_target.axes
            or target.n_classes != first_target.n_classes
            or target.value_range != first_target.value_range
        ):
            return False
        values = inputs.data.detach().cpu().reshape(-1)
        labels = target.data.detach().cpu()
        if not bool(torch.all((values == 0) | (values == 1))) or not bool(torch.isfinite(labels).all()):
            return False
        key = tuple(int(value) for value in values.tolist())
        previous = seen.get(key)
        if previous is not None and not torch.equal(previous, labels):
            return False
        seen[key] = labels
    return len(seen) == 1 << width


class SupportCrossValidator:
    def __init__(self, config: CrossValidationConfig, *, accept_threshold: float) -> None:
        self.config = config
        self.accept_threshold = accept_threshold

    def _fold_indices(self, task: Task) -> list[list[int]]:
        from versal.provenance import example_fingerprint

        groups: dict[str, list[int]] = {}
        for index, pair in enumerate(task.support):
            target = pair[1]
            scalar_class = target.data.numel() == 1 and target.value_type in {ValueType.BINARY, ValueType.CATEGORICAL, ValueType.ORDINAL}
            label = str(int(target.data.item())) if scalar_class else "all"
            groups.setdefault(label, []).append(index)
        folds: list[list[int]] = [[] for _ in range(min(len(task.support), self.config.max_folds))]
        cursor = 0
        for label in sorted(groups):
            indices = sorted(groups[label], key=lambda i: hashlib.sha256(f"{self.config.seed}:{example_fingerprint(task.support[i])}".encode()).digest())
            for index in indices:
                folds[cursor % len(folds)].append(index)
                cursor += 1
        return [sorted(fold) for fold in folds if fold]

    def run(self, task: Task, evaluate_fold: FoldEvaluator, *, deadline: float | None) -> CrossValidationResult:
        return replace(self._run(task, evaluate_fold, deadline=deadline), policy_version=self.config.policy_version)

    def _run(self, task: Task, evaluate_fold: FoldEvaluator, *, deadline: float | None) -> CrossValidationResult:
        from versal.scoring import pooled_metrics
        from versal.utils.deadline import expired

        if not self.config.enabled:
            return CrossValidationResult("disabled")
        scoped = False
        if self.config.scoped_acceptance and task.support:
            field = task.support[0][1]
            if field.value_type in {ValueType.CATEGORICAL, ValueType.ORDINAL} and not {Axis.HEIGHT, Axis.WIDTH, Axis.DEPTH}.intersection(field.axes):
                labels = set()
                for _, target in task.support:
                    valid = torch.isfinite(target.data)
                    if target.mask is not None:
                        valid &= ~target.mask.bool()
                    labels.update(int(value) for value in target.data[valid].unique())
                scoped = len(labels) < int(field.n_classes or 2)
        if complete_boolean_support(task) and not scoped:
            return CrossValidationResult("exhaustive")
        folds = self._fold_indices(task)
        if len(task.support) < 2 or len(folds) < self.config.min_folds:
            return CrossValidationResult("inconclusive", folds_planned=len(folds))
        started = time.perf_counter()
        completed = passed = 0
        evidence: list[dict[str, float]] = []
        for held_out in folds:
            if expired(deadline):
                return CrossValidationResult("inconclusive", len(folds), completed, passed, time.perf_counter() - started)
            indices = set(held_out)
            fold = Task(task.meta, [pair for index, pair in enumerate(task.support) if index not in indices], [task.support[index] for index in held_out])
            seed = self._fold_seed(task, held_out[0])
            try:
                metrics = evaluate_fold(fold, seed, deadline)
            except TimeoutError:
                return CrossValidationResult("inconclusive", len(folds), completed, passed, time.perf_counter() - started)
            if not metrics or expired(deadline):
                return CrossValidationResult("inconclusive", len(folds), completed, passed, time.perf_counter() - started)
            completed += 1
            evidence.append(metrics)
            value = metrics.get("query_quality", self._task_appropriate_value(metrics))
            passed += int(value is not None and value >= self.accept_threshold)
        pooled = pooled_metrics(evidence)
        if self.config.policy_version < 2:
            quality = passed / max(1, completed)
            return CrossValidationResult("passed" if quality > self.config.pass_fraction else "failed", len(folds), completed, passed, time.perf_counter() - started, quality, True)
        quality = pooled.get("query_quality", 0.0)
        defined = bool(pooled.get("query_quality_defined", 0))
        scoped = self.config.scoped_acceptance and bool(pooled.get("query_acceptance_scoped"))
        baseline = pooled.get("query_baseline_quality")
        if self.config.scoped_acceptance and pooled.get("query_score_stat_scope_missing_training", 0):
            defined = False
        status = ("passed" if quality >= self.accept_threshold else "failed") if defined else "inconclusive"
        if scoped and status == "passed" and (baseline is None or quality - baseline <= self.config.baseline_margin):
            status = "failed"
        labels = tuple(sorted(int(key.removeprefix("query_observed_label_")) for key, value in pooled.items() if key.startswith("query_observed_label_") and value))
        return CrossValidationResult(
            status, len(folds), completed, passed, time.perf_counter() - started, quality, defined, baseline, "observed_labels" if scoped else "full_contract", labels
        )

    def _fold_seed(self, task: Task, fold_index: int) -> int:
        from versal.provenance import training_fingerprints

        digest = hashlib.sha256(f"{self.config.seed}:{training_fingerprints(task.support)}:{fold_index}".encode()).digest()
        return int.from_bytes(digest[:8], "big")

    @staticmethod
    def _task_appropriate_value(metrics: dict[str, float]) -> float | None:
        exact = metrics.get("query_task_exact")
        if exact is not None and math.isfinite(float(exact)):
            return float(exact)
        loss = metrics.get("query_loss")
        value = metrics.get("query_accuracy")
        if value is None or not math.isfinite(float(value)) or (loss is not None and not math.isfinite(float(loss))):
            return None
        return float(value)


def fresh_genome_weights(genome: Genome, seed: int) -> Genome:
    """Clone a topology and deterministically reset its task-trained connection weights."""

    rng = random.Random(seed)
    fan_in: dict[int, int] = {}
    for connection in genome.connections:
        if connection.enabled:
            fan_in[connection.out_id] = fan_in.get(connection.out_id, 0) + 1
    tied: dict[int, float] = {}
    connections = []
    for connection in genome.connections:
        sigma = 1.0 / math.sqrt(max(1, fan_in.get(connection.out_id, 1)))
        if connection.tie_group is None:
            weight = rng.gauss(0.0, sigma)
        else:
            weight = tied.setdefault(connection.tie_group, rng.gauss(0.0, sigma))
        connections.append(replace(connection, weight=weight))
    fresh = genome.clone()
    fresh.connections = connections
    fresh.growth_hints = None
    from versal.spatial import SpatialGenome

    if isinstance(fresh, SpatialGenome):
        # Fresh fitting must reset independent copy parameters as well as gene defaults.
        fresh.parameters = {}
    return fresh


def fresh_composition_glue(comp: CompositionGenome, seed: int, *, dense_scale: float | None = None) -> CompositionGenome:
    """Clone composition structure while resetting trainable glue and preserving fixed port maps."""

    rng = random.Random(seed)
    fresh = comp.clone()
    edges = []
    for edge in fresh.edges:
        if edge.port_map is not None or not edge.glue:
            edges.append(edge)
            continue
        source_width = fresh.nodes[edge.in_id].out_width
        if edge.glue_rank > 0:
            sigma = (max(1, source_width) * edge.glue_rank) ** -0.25
        else:
            sigma = dense_scale if dense_scale is not None else 1.0 / math.sqrt(max(1, source_width))
        values = [rng.gauss(0.0, sigma) for _ in range(len(edge.glue))]
        glue = _as_storage(values, edge.glue)
        edges.append(replace(edge, glue=glue))
    fresh.edges = edges
    return fresh


def _as_storage(values: list[float], template: tuple[float, ...] | array) -> tuple[float, ...] | array:
    if isinstance(template, array):
        compact = array("f")
        compact.extend(values)
        return compact
    return tuple(values)

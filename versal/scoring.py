"""
Contract-only quality policies and mergeable evaluation evidence.

No task metadata enters this module. Contexts are fitted on training support; query
predictions only contribute evaluation counts. Status 0 is defined, 1 insufficient
coverage, 2 a non-discriminating baseline, and 3 undefined evidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import torch

from versal.dataset.icarus import Axis, EncodedTask, FieldDescriptor, ValueType
from versal.evolution.registry import Registry
from versal.objectives import ACTIVE_POLICY, LearningPolicy, TrainingContext, context_for, policy_for

SCORING_VERSION = 1
VALIDATION_VERSION = 2
COMPLEXITY_VERSION = 2
POLICY_VERSIONS = {"scoring": SCORING_VERSION, "validation": VALIDATION_VERSION, "complexity": COMPLEXITY_VERSION}
SPATIAL_AXES = {Axis.HEIGHT, Axis.WIDTH, Axis.DEPTH}


def policy_versions(learning: LearningPolicy) -> dict[str, int]:
    if learning == LearningPolicy():
        return dict(POLICY_VERSIONS)
    return {
        "scoring": learning.scoring_version,
        "validation": 3 if learning.scoring_version >= 2 else VALIDATION_VERSION,
        "complexity": COMPLEXITY_VERSION,
        "training": int(learning.objective != "legacy"),
    }


SCORERS: Registry = Registry("contract_score")
KINDS = {"binary": 1, "multilabel": 2, "balanced": 3, "exact": 4, "continuous": 5}


def policy(descriptor: FieldDescriptor) -> str:
    if descriptor.value_type is ValueType.BINARY:
        return "binary"
    if descriptor.value_type is ValueType.MULTILABEL:
        return "multilabel"
    if descriptor.value_type is ValueType.CONTINUOUS:
        return "continuous"
    return "exact" if SPATIAL_AXES.intersection(descriptor.axes) else "balanced"


def _valid(target: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    return torch.isfinite(target) & (torch.ones_like(target, dtype=torch.bool) if mask is None else ~mask.bool())


@dataclass(frozen=True)
class ScoredEncoding(EncodedTask):
    input_shape: tuple[int, ...] = ()
    output_shape: tuple[int, ...] = ()
    support_shapes: tuple[tuple[int, ...], ...] = ()
    query_shapes: tuple[tuple[int, ...], ...] = ()
    learning_policy: LearningPolicy = field(default_factory=ACTIVE_POLICY.get)


def with_shapes(encoded: EncodedTask, input_shape: tuple[int, ...], output_shape: tuple[int, ...]) -> ScoredEncoding:
    return ScoredEncoding(encoded.support_input, encoded.support_target, encoded.query_input, encoded.query_target, input_shape, output_shape, learning_policy=policy_for(encoded))


@dataclass
class ScoreContext:
    descriptor: FieldDescriptor
    kind: str
    constant: torch.Tensor
    scale: torch.Tensor
    baseline: str
    classes: int
    covered: bool
    input_descriptor: FieldDescriptor
    input_shape: tuple[int, ...] = ()
    output_shape: tuple[int, ...] = ()
    learning_policy: LearningPolicy = field(default_factory=LearningPolicy)
    training: TrainingContext | None = None
    observed_labels: tuple[int, ...] = ()

    @classmethod
    def fit(cls, encoded: Any) -> ScoreContext:
        inputs, input_descriptor = encoded.support_input
        target, mask, descriptor = encoded.support_target
        target = target.reshape(target.shape[0], -1).float()
        mask = None if mask is None else mask.reshape(target.shape)
        valid = _valid(target, mask)
        count = valid.sum(dim=0)
        mean = torch.where(valid, target, 0).sum(dim=0) / count.clamp_min(1)
        variance = torch.where(valid, (target - mean).square(), 0).sum(dim=0) / count.clamp_min(1)
        classes = int(descriptor.n_classes or 2)
        kind = policy(descriptor)
        learning = policy_for(encoded)
        observed_labels: tuple[int, ...] = ()
        constant = mean
        covered = bool(valid.any())
        if kind in {"binary", "multilabel"}:
            constant = (mean > 0.5).float()
            observed = target[valid]
            covered = covered and bool((observed == 0).any()) and bool((observed == 1).any())
        elif kind in {"balanced", "exact"}:
            values = target[valid].long()
            counts = torch.bincount(values, minlength=classes) if values.numel() else torch.zeros(classes)
            constant = torch.full_like(mean, float(counts.argmax()))
            if kind == "balanced":
                covered = bool((counts[:classes] > 0).all())
                observed_labels = tuple(int(index) for index in (counts[:classes] > 0).nonzero().flatten())
                if learning.scoped_acceptance:
                    covered = bool(observed_labels)
        base = getattr(encoded, "base", encoded)
        context = cls(
            descriptor,
            kind,
            constant,
            variance.sqrt().clamp_min(1e-6),
            "constant",
            classes,
            covered,
            input_descriptor,
            getattr(base, "input_shape", ()),
            getattr(base, "output_shape", ()),
            learning,
            context_for(encoded) if learning.scoring_version >= 2 or learning.objective != "legacy" else None,
            observed_labels,
        )
        if kind == "continuous" and context.training is not None:
            context.scale = context.training.position_scale(context.training.shape, target.shape[1])
        # Pick once from training support, using the same contract-selected measure.
        choices = [("constant", constant.expand_as(target))]
        for name in ("identity", "last_time"):
            candidate = context._copy(inputs, name, target.shape)
            if candidate is not None:
                choices.append((name, candidate))
        if kind == "continuous":
            context.baseline = min(choices, key=lambda pair: float(torch.where(valid, ((pair[1] - target) / context.scale).square(), 0).sum()))[0]
        else:
            context.baseline = max(
                choices, key=lambda pair: SCORERS.get(kind)({"classes": float(classes), **_classification_stats(kind, pair[1].long(), target.long(), valid, classes)})[0]
            )[0]
        return context

    def bind_shapes(self, input_shape: tuple[int, ...], output_shape: tuple[int, ...]) -> ScoreContext:
        """
        Rebind spatial coordinates without fitting statistics from evaluation targets.
        """
        if not self.output_shape or output_shape == self.output_shape:
            return replace(self, input_shape=input_shape, output_shape=output_shape)
        if len(output_shape) != len(self.output_shape):
            raise ValueError("scoring output rank changed")
        region = tuple(slice(0, min(old, new)) for old, new in zip(self.output_shape, output_shape))
        constant, scale = torch.zeros(output_shape), torch.ones(output_shape)
        constant[region] = self.constant.reshape(self.output_shape)[region]
        scale[region] = self.scale.reshape(self.output_shape)[region]
        covered = self.covered and all(new <= old for old, new in zip(self.output_shape, output_shape))
        if self.kind == "continuous" and self.training is not None:
            scale = self.training.position_scale(output_shape, math.prod(output_shape)).reshape(output_shape)
        return replace(self, constant=constant.flatten(), scale=scale.flatten(), covered=covered, input_shape=input_shape, output_shape=output_shape)

    def _copy(self, inputs: torch.Tensor, name: str, shape: torch.Size) -> torch.Tensor | None:
        source, target = self.input_descriptor, self.descriptor
        if (source.value_type, source.value_range, source.n_classes) != (target.value_type, target.value_range, target.n_classes):
            return None
        if not self.input_shape or not self.output_shape:
            return None
        if name == "identity" and source.axes == target.axes and self.input_shape == self.output_shape:
            values = inputs.reshape(inputs.shape[0], -1)
        elif name == "last_time" and Axis.TIME in source.axes and Axis.TIME not in target.axes:
            time_dim = source.axes.index(Axis.TIME)
            if source.axes[:time_dim] + source.axes[time_dim + 1 :] != target.axes or self.input_shape[:time_dim] + self.input_shape[time_dim + 1 :] != self.output_shape:
                return None
            if inputs.ndim == 3:  # temporal encoder already moved TIME to dimension 1
                values = inputs[:, -1].reshape(inputs.shape[0], -1)
            else:
                values = inputs.reshape(inputs.shape[0], *self.input_shape).select(time_dim + 1, self.input_shape[time_dim] - 1).reshape(inputs.shape[0], -1)
        else:
            return None
        return values if values.shape == shape else None

    def metrics(
        self, raw: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None, inputs: torch.Tensor, *, split: str, exact: torch.Tensor | None = None
    ) -> dict[str, float]:
        target = target.reshape(target.shape[0], -1).to(raw.device)
        mask = None if mask is None else mask.reshape(target.shape).to(raw.device)
        valid = _valid(target, mask)
        stats = {
            "kind": float(KINDS[self.kind]),
            "classes": float(self.classes),
            "invalid_context": float(not self.covered),
            "valid": float(valid.sum()),
            "invalid_prediction": float(not bool(torch.isfinite(raw).all())),
            "invalid_target": float(bool((~torch.isfinite(target) & (torch.ones_like(target, dtype=torch.bool) if mask is None else ~mask.bool())).any())),
        }
        if self.learning_policy.scoring_version >= 2:
            stats.update(policy_version=2.0, scoped_policy=float(self.learning_policy.scoped_acceptance))
            if self.kind == "balanced":
                actual = set(int(label) for label in target[valid].unique())
                stats["scope_missing_training"] = float(bool(actual - set(self.observed_labels)))
                stats.update({f"scope_label_{label}": 1.0 for label in self.observed_labels})
        if self.kind == "continuous":
            prediction = raw.reshape_as(target)
            scale = self.scale.to(raw.device)
            constant = self.constant.to(raw.device)
            baseline = self._copy(inputs, self.baseline, target.shape)
            if baseline is None:
                baseline = constant.expand_as(target)
            stats.update(
                error=float(torch.where(valid, ((prediction - target) / scale).square(), 0).sum()),
                baseline_error=float(torch.where(valid, ((baseline.to(raw.device) - target) / scale).square(), 0).sum()),
            )
        else:
            prediction = raw.argmax(dim=-1).reshape_as(target) if self.kind in {"balanced", "exact"} else (raw.reshape_as(target) > 0).long()
            stats.update(_classification_stats(self.kind, prediction, target.long(), valid, self.classes, exact=exact))
            baseline = self._copy(inputs, self.baseline, target.shape)
            if baseline is None:
                baseline = self.constant.to(raw.device).expand_as(target)
            baseline_stats = _classification_stats(self.kind, baseline.to(raw.device).long(), target.long(), valid, self.classes)
            stats.update({f"baseline_{key}": value for key, value in baseline_stats.items()})
        if self.training is not None and self.learning_policy.objective != "legacy":
            shape = self.training.shape if self.input_descriptor.axes.count(Axis.TIME) and inputs.ndim == 3 else self.output_shape or self.training.shape
            stats["objective_error"] = float(self.training.loss(raw, target, mask, shape=shape, denominator=1))
            stats["objective_weight"] = self.training.weight_sum(target, mask, shape)
            stats["objective_version"] = 1.0
        metrics = metrics_from_stats(stats, split)
        metrics[f"{split}_baseline_kind"] = float({"constant": 0, "identity": 1, "last_time": 2}[self.baseline])
        return metrics


def _classification_stats(kind: str, prediction: torch.Tensor, labels: torch.Tensor, valid: torch.Tensor, classes: int, *, exact: torch.Tensor | None = None) -> dict[str, float]:
    stats = {"correct": float(((prediction == labels) & valid).sum())}
    if kind == "exact":
        exact = ((prediction == labels) | ~valid).all(dim=1) & valid.any(dim=1) if exact is None else exact
        stats.update(exact=float(exact.sum()), examples=float(exact.numel()))
    elif kind == "multilabel":
        stats.update(tp=float(((prediction == 1) & (labels == 1) & valid).sum()), actual=float(((labels == 1) & valid).sum()), predicted=float(((prediction == 1) & valid).sum()))
        tp = ((prediction == 1) & (labels == 1) & valid).sum(dim=0)
        actual = ((labels == 1) & valid).sum(dim=0)
        predicted = ((prediction == 1) & valid).sum(dim=0)
        for i in range(labels.shape[1]):
            stats.update({f"tp_{i}": float(tp[i]), f"actual_{i}": float(actual[i]), f"predicted_{i}": float(predicted[i])})
        stats["labels"] = float(labels.shape[1])
    else:
        for i in range(2 if kind == "binary" else classes):
            stats.update(
                {
                    f"tp_{i}": float(((prediction == i) & (labels == i) & valid).sum()),
                    f"actual_{i}": float(((labels == i) & valid).sum()),
                    f"predicted_{i}": float(((prediction == i) & valid).sum()),
                }
            )
    return stats


@SCORERS.register("binary")
def binary(stats: dict[str, float]) -> tuple[float, int, dict[str, float]]:
    if any(stats.get(f"actual_{i}", 0) == 0 for i in range(2)):
        return 0.0, 1, {}
    return sum(2 * stats[f"tp_{i}"] / max(1, stats[f"actual_{i}"] + stats[f"predicted_{i}"]) for i in range(2)) / 2, 0, {}


@SCORERS.register("balanced")
def balanced(stats: dict[str, float]) -> tuple[float, int, dict[str, float]]:
    count = int(stats["classes"])
    coverage = sum(stats.get(f"actual_{i}", 0) > 0 for i in range(count)) / count
    value = sum(stats.get(f"tp_{i}", 0) / max(1, stats.get(f"actual_{i}", 0)) for i in range(count)) / count
    diagnostics = {"class_coverage": coverage}
    if stats.get("policy_version", 1) >= 2:
        labels = [i for i in range(count) if stats.get(f"scope_label_{i}", 0) > 0]
        observed = len(labels)
        sampled = sum(stats.get(f"tp_{i}", 0) / max(1, stats.get(f"actual_{i}", 0)) for i in labels) / max(1, observed)
        scope_covered = bool(labels) and all(stats.get(f"actual_{i}", 0) > 0 for i in labels)
        diagnostics.update(
            full_quality=value,
            full_quality_defined=float(coverage == 1),
            observed_quality=sampled,
            observed_quality_defined=float(scope_covered),
            observed_classes=float(observed),
            declared_classes=float(count),
            evaluated_classes=float(sum(stats.get(f"actual_{i}", 0) > 0 for i in range(count))),
            unseen_label_count=sum(stats.get(f"actual_{i}", 0) for i in range(count) if i not in labels),
            **{f"observed_label_{i}": 1.0 for i in labels},
        )
        if stats.get("scoped_policy"):
            diagnostics["acceptance_scoped"] = float(observed < count)
            return sampled, int(not scope_covered), diagnostics
    return value, int(coverage < 1), diagnostics


@SCORERS.register("multilabel")
def multilabel(stats: dict[str, float]) -> tuple[float, int, dict[str, float]]:
    tp, actual, predicted = (stats.get(key, 0) for key in ("tp", "actual", "predicted"))
    count = int(stats.get("labels", 0))
    diagnostics = {
        "precision": tp / max(1, predicted),
        "recall": tp / max(1, actual),
        "label_coverage": sum(stats.get(f"actual_{i}", 0) > 0 for i in range(count)) / max(1, count),
        "macro_f1": sum(2 * stats.get(f"tp_{i}", 0) / max(1, stats.get(f"actual_{i}", 0) + stats.get(f"predicted_{i}", 0)) for i in range(count)) / max(1, count),
    }
    return 2 * tp / max(1, actual + predicted), 3 if actual + predicted == 0 else 0, diagnostics


@SCORERS.register("exact")
def exact_score(stats: dict[str, float]) -> tuple[float, int, dict[str, float]]:
    return stats.get("exact", 0) / max(1, stats.get("examples", 0)), 0, {}


@SCORERS.register("continuous")
def continuous(stats: dict[str, float]) -> tuple[float, int, dict[str, float]]:
    baseline_error = stats.get("baseline_error", 0)
    if baseline_error <= 1e-12:
        return 0.0, 2, {}
    return (
        1 - stats.get("error", 0) / baseline_error,
        0,
        {"normalized_mse": stats["error"] / max(1, stats["valid"]), "baseline_normalized_mse": baseline_error / max(1, stats["valid"])},
    )


def metrics_from_stats(stats: dict[str, float], split: str) -> dict[str, float]:
    kind = next(name for name, number in KINDS.items() if number == int(stats["kind"]))
    score, status, diagnostics = SCORERS.get(kind)(stats)
    execution_valid = bool(stats.get("valid", 0)) and not stats.get("invalid_prediction", 0) and not stats.get("invalid_target", 0) and math.isfinite(score)
    if not execution_valid:
        status = 3
    elif stats.get("invalid_context", 0):
        status = 1
    if not math.isfinite(score):
        score, status = 0.0, 3
    if kind != "continuous" and "baseline_correct" in stats:
        baseline_stats = {**stats, **{key.removeprefix("baseline_"): value for key, value in stats.items() if key.startswith("baseline_")}}
        baseline_quality, baseline_status, _ = SCORERS.get(kind)(baseline_stats)
        diagnostics.update(
            baseline_quality=baseline_quality,
            baseline_quality_defined=float(baseline_status == 0 and status == 0),
            baseline_accuracy=stats["baseline_correct"] / max(1, stats["valid"]),
            gain_over_baseline=score - baseline_quality,
        )
    if stats.get("objective_version"):
        diagnostics["objective_loss"] = stats["objective_error"] / max(1e-12, stats["objective_weight"])
    return {
        f"{split}_quality": score,
        f"{split}_evaluation_valid": float(execution_valid),
        f"{split}_quality_status": float(status),
        f"{split}_quality_defined": float(status == 0),
        "scoring_policy_version": float(stats.get("policy_version", SCORING_VERSION)),
        **({"training_objective_version": stats["objective_version"]} if "objective_version" in stats else {}),
        **{f"{split}_{key}": value for key, value in diagnostics.items()},
        **{f"{split}_score_stat_{key}": value for key, value in stats.items()},
    }


def pooled_metrics(metrics: list[dict[str, float]], *, split: str = "query") -> dict[str, float]:
    prefix = f"{split}_score_stat_"
    stats: dict[str, float] = {}
    for item in metrics:
        for key, value in item.items():
            if key.startswith(prefix):
                name = key[len(prefix) :]
                if name in {"kind", "classes", "labels", "baseline_labels", "policy_version", "scoped_policy", "objective_version"}:
                    if name in stats and stats[name] != value:
                        raise ValueError("cannot pool different scoring contracts")
                    stats[name] = value
                else:
                    stats[name] = stats.get(name, 0) + value
    return metrics_from_stats(stats, split) if "kind" in stats else {}

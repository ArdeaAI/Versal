"""
Support-fitted, contract-selected learning objectives shared by every strategy.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Iterator

import torch
import torch.nn.functional as F

from versal.dataset.icarus import Axis, FieldDescriptor, ValueType, loss_fn
from versal.evolution.registry import Registry


@dataclass(frozen=True)
class LearningPolicy:
    objective: str = "legacy"
    weight_cap: float = 20.0
    smoothing: float = 1.0
    min_scale: float = 1e-6
    scoring_version: int = 1
    scoped_acceptance: bool = False
    baseline_margin: float = 0.005

    @classmethod
    def from_table(cls, table: dict[str, Any]) -> LearningPolicy:
        objective = table.get("objective", {})
        value = cls(
            objective=str(objective.get("kind", "legacy")),
            weight_cap=float(objective.get("weight_cap", 20)),
            smoothing=float(objective.get("smoothing", 1)),
            min_scale=float(objective.get("min_scale", 1e-6)),
            scoring_version=int(table.get("scoring_version", 1)),
            scoped_acceptance=bool(table.get("scoped_acceptance", False)),
            baseline_margin=float(table.get("scoped_baseline_margin", 0.005)),
        )
        OBJECTIVES.get(value.objective)
        if value.scoring_version not in {1, 2} or any(not math.isfinite(x) or x <= 0 for x in (value.weight_cap, value.smoothing, value.min_scale)):
            raise ValueError("invalid learning objective configuration")
        if not math.isfinite(value.baseline_margin) or value.baseline_margin < 0 or (value.scoped_acceptance and value.scoring_version < 2):
            raise ValueError("scoped acceptance requires scoring version 2 and a nonnegative baseline margin")
        return value


ACTIVE_POLICY: ContextVar[LearningPolicy] = ContextVar("versal_learning_policy", default=LearningPolicy())


@contextmanager
def use_policy(policy: LearningPolicy) -> Iterator[None]:
    token = ACTIVE_POLICY.set(policy)
    try:
        yield
    finally:
        ACTIVE_POLICY.reset(token)


def policy_for(encoded: Any) -> LearningPolicy:
    return getattr(getattr(encoded, "base", encoded), "learning_policy", ACTIVE_POLICY.get())


def group_indices(descriptor: FieldDescriptor, shape: tuple[int, ...], positions: int) -> torch.Tensor:
    """
    Share statistics across spatial/time coordinates, retaining semantic channels.
    """
    pooled = {Axis.HEIGHT, Axis.WIDTH, Axis.DEPTH, Axis.TIME}
    if len(shape) != len(descriptor.axes) or math.prod(shape) != positions:
        return torch.arange(positions)
    indices = torch.arange(positions)
    groups = torch.zeros(positions, dtype=torch.long)
    for index, (axis, width) in enumerate(zip(descriptor.axes, shape)):
        if axis not in pooled:
            groups = groups * width + (indices // math.prod(shape[index + 1 :])) % width
    return groups


@dataclass
class TrainingContext:
    policy: LearningPolicy
    descriptor: FieldDescriptor
    shape: tuple[int, ...]
    scales: torch.Tensor
    negative: torch.Tensor
    positive: torch.Tensor
    classes: torch.Tensor
    total_weight: float

    @classmethod
    def fit(cls, encoded: Any, policy: LearningPolicy) -> TrainingContext:
        target, mask, descriptor = encoded.support_target
        base = getattr(encoded, "base", encoded)
        shape = tuple(getattr(base, "output_shape", ()))
        if Axis.TIME in descriptor.axes and encoded.support_input[0].ndim == 3 and len(shape) == len(descriptor.axes):
            time_index = descriptor.axes.index(Axis.TIME)
            shape = (shape[time_index], *shape[:time_index], *shape[time_index + 1 :])
            from dataclasses import replace

            descriptor = replace(descriptor, axes=(Axis.TIME, *descriptor.axes[:time_index], *descriptor.axes[time_index + 1 :]))
        labels = target.detach().cpu().reshape(target.shape[0], -1).double()
        valid = torch.isfinite(labels)
        if mask is not None:
            valid &= ~mask.detach().cpu().reshape_as(labels).bool()
        groups = group_indices(descriptor, shape, labels.shape[1])
        count = int(groups.max()) + 1
        observed = valid.sum(dim=0).double()
        counts = torch.zeros(count, dtype=torch.float64).scatter_add_(0, groups, observed)
        sums = torch.zeros_like(counts).scatter_add_(0, groups, torch.where(valid, labels, 0).sum(dim=0))
        means = sums / counts.clamp_min(1)
        squares = torch.where(valid, (labels - means[groups]).square(), 0).sum(dim=0)
        variance = torch.zeros_like(counts).scatter_add_(0, groups, squares) / counts.clamp_min(1)
        scales = torch.where((counts > 1) & (variance > 0), variance.sqrt().clamp_min(policy.min_scale), 1.0)
        positives = torch.zeros_like(counts).scatter_add_(0, groups, ((labels == 1) & valid).sum(dim=0).double())
        negatives = counts - positives
        weights = [(counts + 2 * policy.smoothing) / (2 * (values + policy.smoothing)) for values in (negatives, positives)]
        negative, positive = [torch.where((negatives > 0) & (positives > 0), weight.clamp_max(policy.weight_cap), 1.0) for weight in weights]
        classes = torch.ones(int(descriptor.n_classes or 2), dtype=torch.float64)
        if descriptor.value_type in {ValueType.CATEGORICAL, ValueType.ORDINAL}:
            actual = torch.bincount(labels[valid].long(), minlength=len(classes)).double()
            if len(actual) != len(classes):
                raise ValueError("target class exceeds its contract")
            represented = max(1, int((actual > 0).sum()))
            classes = torch.where(actual > 0, (actual.sum() + represented * policy.smoothing) / (represented * (actual + policy.smoothing)), 1.0)
            classes.clamp_(max=policy.weight_cap)
            denominator = classes[labels[valid].long()].sum()
        elif descriptor.value_type in {ValueType.BINARY, ValueType.MULTILABEL}:
            denominator = torch.where(labels == 1, positive[groups], negative[groups])[valid].sum()
        else:
            denominator = valid.sum()
        return cls(policy, descriptor, shape, scales.float(), negative.float(), positive.float(), classes.float(), float(denominator))

    def position_scale(self, shape: tuple[int, ...], positions: int) -> torch.Tensor:
        groups = group_indices(self.descriptor, shape, positions)
        if int(groups.max()) >= len(self.scales):
            raise ValueError("objective channel layout differs from fitted support")
        return self.scales[groups]

    def weight_sum(self, target: torch.Tensor, mask: torch.Tensor | None, shape: tuple[int, ...] | None = None) -> float:
        valid = torch.ones_like(target, dtype=torch.bool) if mask is None else ~mask.to(target.device).bool()
        clean = torch.where(valid, target, 0)
        if self.descriptor.value_type in {ValueType.CATEGORICAL, ValueType.ORDINAL}:
            weights = self.classes.to(target.device)[clean.long()]
        elif self.descriptor.value_type in {ValueType.BINARY, ValueType.MULTILABEL}:
            groups = group_indices(self.descriptor, self.shape if shape is None else shape, target.shape[-1])
            weights = torch.where(clean == 1, self.positive[groups].to(target.device), self.negative[groups].to(target.device))
        else:
            weights = torch.ones_like(target)
        return float((weights * valid).sum())

    def loss(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None,
        *,
        shape: tuple[int, ...] | None = None,
        denominator: float | None = None,
    ) -> torch.Tensor:
        if self.policy.objective == "legacy":
            return loss_fn(prediction, target, self.descriptor, mask)
        target = target.to(prediction.device)
        valid = torch.ones_like(target, dtype=torch.bool) if mask is None else ~mask.to(prediction.device).bool()
        clean = torch.where(valid, target, 0)
        kind = self.descriptor.value_type
        if kind in {ValueType.CATEGORICAL, ValueType.ORDINAL}:
            raw = torch.where(valid.unsqueeze(-1), prediction, 0)
            elementwise = F.cross_entropy(raw.reshape(-1, raw.shape[-1]), clean.reshape(-1).long(), reduction="none").reshape_as(target)
            weight = self.classes.to(prediction.device)[clean.long()]
        else:
            raw = torch.where(valid, prediction.reshape_as(target), 0)
            groups = group_indices(self.descriptor, self.shape if shape is None else shape, target.shape[-1])
            if kind in {ValueType.BINARY, ValueType.MULTILABEL}:
                elementwise = F.binary_cross_entropy_with_logits(raw, clean.float(), reduction="none")
                weight = torch.where(clean == 1, self.positive[groups].to(raw.device), self.negative[groups].to(raw.device))
            else:
                elementwise = ((raw - clean) / self.scales[groups].to(raw.device)).square()
                weight = torch.ones_like(target)
        weighted = weight * valid
        normalizer = weighted.sum().clamp_min(1e-12) if denominator is None else max(1e-12, denominator)
        return (elementwise * weighted).sum() / normalizer


OBJECTIVES: Registry = Registry("training_objective")


@OBJECTIVES.register("legacy")
@OBJECTIVES.register("contract_balanced_v1")
def fit_objective(encoded: Any, policy: LearningPolicy) -> TrainingContext:
    return TrainingContext.fit(encoded, policy)


def context_for(encoded: Any) -> TrainingContext:
    base = getattr(encoded, "base", encoded)
    policy = policy_for(encoded)
    signature = (id(encoded.support_target[0]), id(encoded.support_target[1]), policy, tuple(getattr(base, "output_shape", ())))
    cached = getattr(base, "_training_context", None)
    if cached is None or cached[0] != signature:
        cached = (signature, OBJECTIVES.get(policy.objective)(encoded, policy))
        if hasattr(base, "__dict__"):
            object.__setattr__(base, "_training_context", cached)
    return cached[1]


def objective_loss(encoded: Any, raw: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if policy_for(encoded).objective == "legacy":
        return loss_fn(raw, target, encoded.support_target[2], mask)
    return context_for(encoded).loss(raw, target, mask)

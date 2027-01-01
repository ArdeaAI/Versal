"""Evaluation: score a decoded substrate on an Icarus task.

A thin orchestration over the existing torch path in `versal/dataset/icarus.py`. The task is
encoded once (the trial caches the result) and every candidate is scored against the cached
tensors. Dispatch on `value_type` lives entirely in the Icarus `loss_fn`/`Level0Encoder`, so
nothing here special-cases a rung.
"""

from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, cast

import torch

if TYPE_CHECKING:
    from versal.substrate import RefineGraphNet

from versal.dataset.icarus import (
    EncodedTask,
    FieldDescriptor,
    Level0Encoder,
    Task,
    ValueType,
    as_logits,
    encode_task,
    loss_fn,
    model_output_features,
    target_positions,
)


class DecodingEncoder(Protocol):
    """The only encoder surface evaluation needs: prediction -> labels/values for accuracy.

    `Level0Encoder` and the temporal encoder both satisfy it, so the same scoring path serves the
    flat and the stepped substrates."""

    def decode(self, prediction: torch.Tensor, descriptor: FieldDescriptor) -> torch.Tensor: ...


class EncodedSupport(Protocol):
    """Support tensors shared by ordinary and structured task encodings."""

    @property
    def support_input(self) -> tuple[torch.Tensor, FieldDescriptor]: ...

    @property
    def support_target(self) -> tuple[torch.Tensor, torch.Tensor | None, FieldDescriptor]: ...


# Regression "correct" tolerance: an output counts as correct if it lands within this fraction of the
# target's spread. Exact float equality (the class path) is always wrong for CONTINUOUS targets, which
# would leave continuous rungs (pole/double_pole) with a flat-zero accuracy and no fitness signal.
_CONTINUOUS_TOLERANCE = 0.1


def encode(task: Task, encoder: Level0Encoder) -> EncodedTask:
    """Encode a whole task into cached, model-ready tensors (support + query)."""
    from versal.scoring import with_shapes

    encoded = fit_query_target(encode_task(task, encoder))
    input_shape = tuple(max(pair[0].data.shape[dim] for pair in task.support) for dim in range(task.support[0][0].data.ndim))
    output_shape = tuple(max(pair[1].data.shape[dim] for pair in task.support) for dim in range(task.support[0][1].data.ndim))
    shaped = with_shapes(encoded, input_shape, output_shape)
    return replace(shaped, support_shapes=tuple(tuple(pair[1].data.shape) for pair in task.support), query_shapes=tuple(tuple(pair[1].data.shape) for pair in task.query))


def fit_query_target(encoded: EncodedTask) -> EncodedTask:
    """Fit query targets to the support-sized model head.

    Padding is masked out; wider targets are cropped to the shared overlap. The adjustment lives
    here because the encoder is vendored.
    """
    if encoded.query_target is None:
        return encoded
    target, mask, descriptor = encoded.query_target
    width = encoded.support_target[0].shape[1]
    if target.shape[1] == width:
        return encoded
    if mask is None:
        mask = torch.zeros(target.shape, dtype=torch.bool)
    if target.shape[1] > width:
        target, mask = target[:, :width], mask[:, :width]
    else:
        pad = width - target.shape[1]
        target = torch.cat([target, torch.zeros(target.shape[0], pad, dtype=target.dtype)], dim=1)
        mask = torch.cat([mask, torch.ones(target.shape[0], pad, dtype=torch.bool)], dim=1)
    return replace(encoded, query_target=(target, mask, descriptor))


def without_query(encoded: EncodedTask) -> EncodedTask:
    """Return the search-time view of a task, with held-out query tensors inaccessible.

    Callers opt into this view through orchestrator configuration.  Keeping it as a distinct
    object makes accidental query evaluation impossible rather than merely promising not to read
    the resulting metric.
    """

    return replace(encoded, query_input=None, query_target=None)


def input_width(encoded: EncodedSupport) -> int:
    """Width of the encoded input vector (the substrate's input-node count)."""
    tensor, _descriptor = encoded.support_input
    return int(tensor.shape[1])


def output_features(encoded: EncodedSupport) -> int:
    """Number of output units the substrate must emit for this task's target."""
    target, _mask, descriptor = encoded.support_target
    return model_output_features(descriptor, target_positions(target))


def support_loss(module: torch.nn.Module, encoded: EncodedTask) -> torch.Tensor:
    """Differentiable loss on the support set, for the gradient train operator."""
    custom_loss = getattr(module, "training_loss", None)
    if custom_loss is not None:
        return custom_loss(encoded)
    x, _descriptor = encoded.support_input
    target, mask, descriptor = encoded.support_target
    raw = as_logits(module(x), descriptor, target_positions(target))
    from versal.objectives import objective_loss

    return objective_loss(encoded, raw, target, mask)


def support_loss_deep(module: torch.nn.Module, encoded: EncodedTask) -> torch.Tensor:
    """Deep-supervised support loss for the refine substrate (TRM): a loss at EVERY refinement pass
    against the same target, weighted toward the later (more refined) passes and normalized so the
    scale matches the single-pass loss. Backprop flows through the full recursion. Requires a module
    exposing `refine_trace` (RefineGraphNet); callers fall back to `support_loss` otherwise."""
    x, _descriptor = encoded.support_input
    target, mask, descriptor = encoded.support_target
    trace = cast("RefineGraphNet", module).refine_trace(x)  # [batch, steps, n_outputs]
    steps = trace.shape[1]
    total = torch.zeros((), dtype=trace.dtype)
    weight_sum = 0.0
    positions = target_positions(target)
    for step in range(steps):
        weight = float(step + 1)  # later passes carry more weight: the answer should keep improving
        raw = as_logits(trace[:, step], descriptor, positions)
        from versal.objectives import objective_loss

        total = total + weight * objective_loss(encoded, raw, target, mask)
        weight_sum += weight
    return total / weight_sum


def split_metrics_from_raw(raw: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None, descriptor, encoder: DecodingEncoder) -> tuple[float, float]:
    """Accuracy (via decode) and dispatched loss from an ALREADY-COMPUTED logits tensor.

    The single source of the metric math: the per-candidate path and the population/sample-batched
    paths all delegate here so their numbers can never drift apart."""
    loss = loss_fn(raw, target, descriptor, mask)
    if descriptor.value_type is ValueType.CONTINUOUS:
        # Compare in the same (normalized) space the loss uses: within-tolerance fraction, not exact match.
        spread = (target.max() - target.min()).clamp_min(1e-6)
        correct = (raw - target).abs() <= _CONTINUOUS_TOLERANCE * spread
    else:
        predictions = encoder.decode(raw, descriptor)
        correct = predictions == target.to(torch.long)
    if mask is not None:
        valid = ~mask
        accuracy = (correct & valid).sum().float() / valid.sum().clamp_min(1.0)
    else:
        accuracy = correct.float().mean()
    return float(accuracy), float(loss)


def _split_metrics(module: torch.nn.Module, encoded_input: tuple, encoded_target: tuple, encoder: DecodingEncoder) -> tuple[float, float]:
    """Accuracy (via decode) and dispatched loss for one encoded (input, target) split."""
    x, _descriptor = encoded_input
    target, mask, descriptor = encoded_target
    raw = as_logits(module(x), descriptor, target_positions(target))
    return split_metrics_from_raw(raw, target, mask, descriptor, encoder)


def evaluate(module: torch.nn.Module, encoded: EncodedTask, encoder: DecodingEncoder) -> dict[str, float]:
    """Support- and query-set metrics. Support fit rewards capacity (structure improves it even when
    the held-out query, being tiny/non-generalizable, cannot); query fit measures generalization."""
    from versal.structured import StructuredGridEncoded, evaluate_structured_grid

    if isinstance(encoded, StructuredGridEncoded):
        return evaluate_structured_grid(module, encoded, encoder)
    from versal.scoring import ScoreContext

    context = ScoreContext.fit(encoded)
    metrics = {"query_accuracy": 0.0, "query_loss": float("inf")}
    with torch.no_grad():
        for split in ("support", "query"):
            inputs, targets = getattr(encoded, f"{split}_input"), getattr(encoded, f"{split}_target")
            if inputs is None or targets is None:
                continue
            x, _ = inputs
            target, mask, descriptor = targets
            raw = as_logits(module(x), descriptor, target_positions(target))
            accuracy, loss = split_metrics_from_raw(raw, target, mask, descriptor, encoder)
            metrics.update({f"{split}_accuracy": accuracy, f"{split}_loss": loss})
            shapes = getattr(encoded, f"{split}_shapes", ())
            exact = None
            if context.kind == "exact" and shapes:
                prediction = raw.argmax(dim=-1).reshape_as(target)
                valid = torch.ones_like(target, dtype=torch.bool) if mask is None else ~mask
                exact = ((prediction == target) | ~valid).reshape(len(target), -1).all(dim=1) & valid.reshape(len(target), -1).any(dim=1)
                exact &= torch.tensor([shape == context.output_shape for shape in shapes], device=exact.device)
            metrics.update(context.metrics(raw, target, mask, x, split=split, exact=exact))
    return metrics

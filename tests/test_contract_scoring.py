from dataclasses import replace

import pytest
import torch

from versal.cross_validation import CrossValidationConfig, SupportCrossValidator
from versal.dataset.icarus import Axis, EncodedTask, Field, FieldDescriptor, Level0Encoder, Task, TaskKind, TaskMeta, ValueType
from versal.evaluation import encode, evaluate
from versal.orchestrator import Orchestrator
from versal.provenance import example_fingerprint
from versal.scoring import ScoreContext, pooled_metrics, with_shapes


def encoding(target, kind=ValueType.BINARY, *, classes=None, inputs=None, input_descriptor=None, target_axes=(Axis.CHANNEL,), mask=None):
    target = torch.as_tensor(target, dtype=torch.float32)
    descriptor = FieldDescriptor(target_axes, kind, classes, None)
    if inputs is None:
        inputs = torch.zeros_like(target)
    return EncodedTask((inputs, input_descriptor or descriptor), (target, mask, descriptor), None, None)


def metrics(encoded, prediction, *, split="support"):
    target, mask, _ = encoded.support_target
    return ScoreContext.fit(encoded).metrics(torch.as_tensor(prediction, dtype=torch.float32), target, mask, encoded.support_input[0], split=split)


def test_binary_scores_are_label_symmetric_and_respect_masks():
    target = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]])
    raw = torch.tensor([[-2.0, 3.0, 2.0], [-1.0, -1.0, 2.0]])
    mask = torch.tensor([[False, True, False], [False, False, False]])
    original = metrics(encoding(target, mask=mask), raw)
    inverted = metrics(encoding(1 - target, mask=mask), -raw)
    assert original["support_quality"] == pytest.approx(inverted["support_quality"])
    assert original["support_quality"] == pytest.approx((4 / 5 + 4 / 5) / 2)


def test_absent_classes_are_inconclusive_instead_of_perfect():
    encoded = encoding([[0], [0], [0]], ValueType.CATEGORICAL, classes=4)
    result = metrics(encoded, [[[10, 0, 0, 0]]] * 3)
    assert result["support_quality"] == 0.25
    assert result["support_quality_defined"] == 0
    assert result["support_quality_status"] == 1
    assert result["support_class_coverage"] == 0.25


def test_empty_multilabel_predictions_do_not_win_on_negative_cells():
    targets = torch.zeros(8, 128)
    targets[:, 3] = 1
    result = metrics(encoding(targets, ValueType.MULTILABEL), torch.full_like(targets, -10))
    assert result["support_quality"] == 0
    assert result["support_recall"] == 0
    assert result["support_label_coverage"] == 1 / 128
    assert result["support_quality_defined"] == 1
    undefined = metrics(encoding(torch.zeros(3, 4), ValueType.MULTILABEL), torch.full((3, 4), -10.0))
    assert not undefined["support_quality_defined"]


def test_continuous_baseline_uses_last_time_only_for_matching_contract():
    descriptor = FieldDescriptor((Axis.TIME, Axis.CHANNEL), ValueType.CONTINUOUS, None, (-2.0, 2.0))
    inputs = torch.tensor([[[0.1, 0.4], [0.2, 0.8]], [[0.9, 0.1], [0.7, 0.4]], [[0.4, 0.2], [0.3, 0.6]]])
    target = inputs[:, -1] + 0.01
    encoded = encoding(target, ValueType.CONTINUOUS, inputs=inputs, input_descriptor=descriptor)
    encoded = replace(encoded, support_target=(target, None, FieldDescriptor((Axis.CHANNEL,), ValueType.CONTINUOUS, None, (-2.0, 2.0))))
    encoded = with_shapes(encoded, (2, 2), (2,))
    context = ScoreContext.fit(encoded)
    assert context.baseline == "last_time"
    assert context.metrics(target + 0.1, target, None, inputs, split="support")["support_quality"] < -90
    incompatible = replace(encoded, support_target=(target, None, replace(encoded.support_target[2], value_range=(0.0, 1.0))))
    assert ScoreContext.fit(incompatible).baseline == "constant"
    wrong_axes = replace(encoded, support_target=(target, None, replace(encoded.support_target[2], axes=(Axis.EXTRA,))))
    assert ScoreContext.fit(wrong_axes).baseline == "constant"


def test_zero_error_baseline_and_no_valid_targets_have_explicit_status():
    encoded = with_shapes(encoding([[1.0], [2.0]], ValueType.CONTINUOUS, inputs=torch.tensor([[1.0], [2.0]])), (1,), (1,))
    result = metrics(encoded, [[1.0], [2.0]])
    assert result["support_baseline_kind"] == 1
    assert result["support_quality_status"] == 2
    assert result["support_quality"] == 0
    empty = metrics(encoding([[0.0], [1.0]], mask=torch.ones(2, 1, dtype=torch.bool)), [[-1.0], [1.0]])
    assert empty["support_quality_status"] == 3


def test_categorical_spatial_quality_requires_exact_shapes():
    encoded = encoding([[0, 1], [1, 0]], ValueType.CATEGORICAL, classes=2, target_axes=(Axis.HEIGHT, Axis.WIDTH))
    context = ScoreContext.fit(encoded)
    logits = torch.tensor([[[10.0, -10.0], [-10.0, 10.0]], [[-10.0, 10.0], [10.0, -10.0]]])
    value = context.metrics(logits, encoded.support_target[0], None, encoded.support_input[0], split="support", exact=torch.tensor([True, False]))
    assert value["support_quality"] < 0.95


def test_policy_is_metadata_agnostic_and_query_cannot_change_support_or_acceptance(xor_task):
    first = xor_task
    second = Task(replace(first.meta, name="unrelated", rung=999, class_names=["cat", "dog"]), first.support, [(x, replace(y, data=1 - y.data)) for x, y in first.query])
    model = torch.nn.Linear(2, 1)
    left, right = (evaluate(model, encode(task, Level0Encoder(2)), Level0Encoder(2)) for task in (first, second))
    assert {k: v for k, v in left.items() if k.startswith("support_")} == {k: v for k, v in right.items() if k.startswith("support_")}
    owner = object.__new__(Orchestrator)
    owner.accept_metric, owner.accept_threshold = "support_quality", 0.95
    assert owner._accepts_metrics(left) == owner._accepts_metrics(right)
    assert example_fingerprint(first.support[0]) == example_fingerprint(second.support[0])


def test_pooled_folds_cover_all_rows_and_reject_a_weak_majority():
    pairs = []
    for index in range(20):
        source = Field(torch.tensor([float(index)]), (Axis.CHANNEL,), ValueType.CONTINUOUS, None, None, None)
        target = Field(torch.tensor([index % 2]), (Axis.CHANNEL,), ValueType.CATEGORICAL, 2, None, None)
        pairs.append((source, target))
    task = Task(TaskMeta(9, TaskKind.MAP, "metadata_only", True), pairs, [])
    validator = SupportCrossValidator(CrossValidationConfig(enabled=True, max_folds=5), accept_threshold=0.95)
    seen, seeds = [], []

    def evaluate_fold(fold, seed, deadline):
        seen.extend(int(source.data.item()) for source, _ in fold.query)
        seeds.append(seed)
        encoded = encode(fold, Level0Encoder(1))
        assert encoded.query_target is not None and encoded.query_input is not None
        labels, mask, _ = encoded.query_target
        # Incorrect on one quarter of support. A per-fold majority is not the gate.
        predicted = torch.where(torch.tensor([int(source.data.item()) % 4 == 0 for source, _ in fold.query]).unsqueeze(1), 1 - labels, labels)
        logits = torch.nn.functional.one_hot(predicted.long(), 2).float() * 10
        return ScoreContext.fit(encoded).metrics(logits, labels, mask, encoded.query_input[0], split="query")

    result = validator.run(task, evaluate_fold, deadline=None)
    assert sorted(seen) == list(range(20))
    assert result.folds_completed == 5 and result.status == "failed"
    assert result.quality == pytest.approx(0.75)
    original_seeds = list(seeds)
    seeds.clear()
    validator.run(Task(replace(task.meta, name="different", rung=-1), pairs, []), evaluate_fold, deadline=None)
    assert seeds == original_seeds


def test_pooling_counts_is_not_the_mean_of_fold_f1():
    encoded = encoding([[0], [1], [0], [1]])
    context = ScoreContext.fit(encoded)
    counts = [
        context.metrics(torch.tensor([[-2.0]]), torch.tensor([[0.0]]), None, torch.zeros(1, 1), split="query"),
        context.metrics(torch.tensor([[2.0], [-2.0], [2.0]]), torch.tensor([[1.0], [0.0], [1.0]]), None, torch.zeros(3, 1), split="query"),
    ]
    assert pooled_metrics(counts)["query_quality"] == 1
    assert pooled_metrics(counts)["query_quality_defined"] == 1


def test_discrete_baseline_is_selected_on_support_only():
    target = torch.tensor([[0.0], [1.0], [0.0], [1.0]])
    encoded = with_shapes(encoding(target, inputs=target.clone()), (1,), (1,))
    context = ScoreContext.fit(encoded)
    assert context.baseline == "identity"
    # On query, a constant would outperform the fixed identity baseline.
    query = torch.tensor([[1.0], [0.0], [1.0], [0.0]])
    result = context.metrics(query * 4 - 2, query, None, target, split="query")
    assert result["query_quality"] == 1
    assert result["query_baseline_quality"] == 0
    assert result["query_baseline_kind"] == 1
    assert context.baseline == "identity"


def test_nonfinite_unmasked_targets_cannot_be_silently_ignored():
    encoded = encoding([[0.0], [1.0], [float("nan")]])
    result = metrics(encoded, [[-1.0], [1.0], [-1.0]])
    assert result["support_quality_defined"] == 0
    assert result["support_quality_status"] == 3

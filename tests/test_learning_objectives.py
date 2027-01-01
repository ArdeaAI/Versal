from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from tests.test_contract_scoring import encoding, metrics
from tests.test_interleaved import _policy
from tests.test_orchestrator import _orchestrator
from versal.cross_validation import CrossValidationConfig, SupportCrossValidator
from versal.dataset.icarus import Axis, Field, Level0Encoder, Task, TaskKind, TaskMeta, ValueType
from versal.evaluation import encode, evaluate, support_loss
from versal.objectives import LearningPolicy, context_for, use_policy
from versal.scoring import ScoreContext, policy_versions, with_shapes
from versal.strategy_common import StrategyResult
from versal.strategy_sessions import replay_state, restore_replay

POLICY = LearningPolicy(objective="contract_balanced_v1", scoring_version=2, scoped_acceptance=True)


def shaped(target, kind=ValueType.BINARY, *, shape=None, **kwargs):
    encoded = encoding(target, kind, **kwargs)
    return replace(with_shapes(encoded, (encoded.support_input[0].shape[-1],), shape or (encoded.support_target[0].shape[-1],)), learning_policy=POLICY)


def test_binary_weights_smooth_cap_mask_and_preserve_absent_channels():
    target = torch.tensor([[0.0, 0], [0, 0], [0, 0], [1, 0], [1, 0]])
    mask = torch.zeros_like(target, dtype=torch.bool)
    mask[-1, 0] = True
    encoded = shaped(target, mask=mask)
    context = context_for(encoded)
    assert context.negative.tolist() == pytest.approx([0.75, 1])
    assert context.positive.tolist() == pytest.approx([1.5, 1])
    raw = torch.arange(10, dtype=torch.float32).reshape_as(target) / 4
    weights = torch.where(target == 1, context.positive, context.negative) * ~mask
    expected = (F.binary_cross_entropy_with_logits(raw, target, reduction="none") * weights).sum() / weights.sum()
    assert context.loss(raw, target, mask) == pytest.approx(float(expected))
    rare = context_for(shaped([[0.0]] * 1000 + [[1.0]]))
    assert rare.positive.item() == 20


def test_categorical_loss_keeps_absent_classes_in_the_head():
    encoded = shaped([[0], [0], [0], [2]], ValueType.CATEGORICAL, classes=4)
    context = context_for(encoded)
    assert context.classes.tolist() == pytest.approx([0.75, 1, 1.5, 1])
    raw = torch.zeros(4, 1, 4, requires_grad=True)
    loss = context.loss(raw, encoded.support_target[0], None)
    loss.backward()
    assert raw.grad is not None and raw.grad.shape == (4, 1, 4)
    assert (raw.grad[..., 1] > 0).all() and (raw.grad[..., 3] > 0).all()


def test_continuous_scale_pools_positions_per_channel_and_handles_constant_cells():
    encoded = shaped([[0, 2, 9, 9], [0, 2, 9, 9]], ValueType.CONTINUOUS, shape=(2, 2), target_axes=(Axis.CHANNEL, Axis.TIME))
    context = context_for(encoded)
    assert context.scales.tolist() == [1, 1]
    # Every coordinate was constant across examples; pooling time still recovers
    # the within-channel signal instead of amplifying it by 1e6.
    assert context.position_scale((2, 4), 8).tolist() == [1] * 8
    tiny = context_for(shaped([[0.0], [1e-9]], ValueType.CONTINUOUS))
    assert tiny.scales.item() == pytest.approx(1e-6)
    spatial = shaped([[0, 2, 4, 6]], ValueType.CONTINUOUS, shape=(2, 2), target_axes=(Axis.HEIGHT, Axis.WIDTH))
    assert context_for(spatial).scales.item() == pytest.approx(5**0.5)
    result = metrics(shaped([[0, 2, 4, 6], [1, 3, 5, 7]], ValueType.CONTINUOUS, shape=(2, 2), target_axes=(Axis.HEIGHT, Axis.WIDTH)), [[100] * 4] * 2)
    assert result["support_quality"] < -100


def test_microbatch_gradient_and_pooled_objective_equal_whole_support():
    target = torch.tensor([[0.0, 1, 0, 0], [0, 0, 0, 0], [1, 1, 0, 1]])
    mask = torch.tensor([[False] * 4, [False, True, False, False], [False] * 4])
    encoded = shaped(target, shape=(2, 2), target_axes=(Axis.HEIGHT, Axis.WIDTH), mask=mask)
    context = context_for(encoded)
    whole = torch.randn_like(target).requires_grad_()
    context.loss(whole, target, mask).backward()
    pieces = whole.detach().clone().requires_grad_()
    for index in range(3):
        context.loss(pieces[index : index + 1], target[index : index + 1], mask[index : index + 1], denominator=context.total_weight).backward()
    assert whole.grad is not None and pieces.grad is not None
    assert torch.allclose(whole.grad, pieces.grad)
    assert context.total_weight == pytest.approx(context.weight_sum(target, mask))


def test_query_does_not_fit_objective_and_replay_restores_original_policy():
    encoded = shaped([[0.0], [0], [1]], inputs=torch.tensor([[1.0], [2], [3]]))
    model = torch.nn.Linear(1, 1)
    first = support_loss(model, encoded)
    changed = replace(encoded, query_input=encoded.support_input, query_target=(torch.ones(100, 1), None, encoded.support_target[2]))
    assert torch.equal(first, support_loss(model, changed))
    replay = restore_replay(replay_state([(encoded, "in", "out", encoded.support_input[0])]))[0][0]
    assert replay.learning_policy == POLICY
    assert torch.equal(first, support_loss(model, replay))
    scored = evaluate(model, encoded, Level0Encoder(1))
    assert scored["support_objective_loss"] == pytest.approx(float(first.detach()))
    assert "support_loss" in scored and scored["training_objective_version"] == 1


def categorical_task(labels, classes=4):
    pairs = [
        (
            Field(torch.tensor([float(i)]), (Axis.CHANNEL,), ValueType.CONTINUOUS, None, None, None),
            Field(torch.tensor([label]), (Axis.CHANNEL,), ValueType.CATEGORICAL, classes, None, None),
        )
        for i, label in enumerate(labels)
    ]
    return Task(TaskMeta(900, TaskKind.MAP, "anonymous", True), pairs, [])


def perfect_fold(fold, seed, deadline):
    encoded = encode(fold, Level0Encoder(1))
    assert encoded.query_target is not None and encoded.query_input is not None
    target, mask, descriptor = encoded.query_target
    assert descriptor.n_classes is not None
    raw = F.one_hot(target.long(), descriptor.n_classes).float() * 10
    return ScoreContext.fit(encoded).metrics(raw, target, mask, encoded.query_input[0], split="query")


def test_scoped_acceptance_requires_support_baseline_gain_and_completed_validation(tmp_path, solving_genome):
    owner = _orchestrator(tmp_path, table=_policy(search_metric="support_quality", accept_metric="support_quality", scoring_version=2, scoped_acceptance=True))
    encoded = shaped([[0], [1], [2]] * 20, ValueType.CATEGORICAL, classes=4)
    evidence = metrics(encoded, F.one_hot(encoded.support_target[0].long(), 4).float() * 10)
    assert evidence["support_quality"] == 1 and evidence["support_full_quality"] == 0.75
    assert owner._accepts_metrics(evidence)
    candidate = StrategyResult("direct", 1, 0, champion_genome=solving_genome, champion_metrics=evidence)
    assert not owner._accepts_result(candidate)
    validator = SupportCrossValidator(CrossValidationConfig(enabled=True, policy_version=3, scoped_acceptance=True), accept_threshold=0.95)
    with use_policy(POLICY):
        validation = validator.run(categorical_task([0, 1, 2] * 20), perfect_fold, deadline=None)
    assert validation.status == "passed" and validation.folds_completed == 5
    assert validation.acceptance_scope == "observed_labels" and validation.observed_labels == (0, 1, 2)
    candidate.validation_status = validation.status
    assert owner._accepts_result(candidate)
    single = shaped([[0]] * 8, ValueType.CATEGORICAL, classes=24)
    constant = metrics(single, F.one_hot(single.support_target[0].long(), 24).float() * 10)
    assert constant["support_quality"] == 1 and not owner._accepts_metrics(constant)
    with use_policy(POLICY):
        assert validator.run(categorical_task([0] * 10, classes=24), perfect_fold, deadline=None).status == "failed"


def test_scoped_fold_missing_training_label_is_inconclusive():
    validator = SupportCrossValidator(CrossValidationConfig(enabled=True, policy_version=3, scoped_acceptance=True), accept_threshold=0.95)
    with use_policy(POLICY):
        result = validator.run(categorical_task([0] * 12 + [1]), perfect_fold, deadline=None)
    assert result.status == "inconclusive" and not result.quality_defined
    assert result.observed_labels == (0, 1)


def test_query_scope_is_frozen_and_unseen_labels_still_count_in_full_evaluation():
    context = ScoreContext.fit(shaped([[0], [1], [2]] * 3, ValueType.CATEGORICAL, classes=4))
    target = torch.tensor([[0], [1], [2], [3]])
    raw = F.one_hot(torch.tensor([[0], [1], [2], [0]]), 4).float() * 10
    result = context.metrics(raw, target, None, torch.zeros(4, 1), split="query")
    assert result["query_quality"] == 1 and result["query_full_quality"] == 0.75
    assert result["query_observed_classes"] == 3 and result["query_evaluated_classes"] == 4
    assert result["query_unseen_label_count"] == 1 and result["query_score_stat_valid"] == 4
    assert result["query_full_quality_defined"] == 1


def test_legacy_policy_is_unchanged_and_policy_identity_distinguishes_new_objective():
    legacy = LearningPolicy.from_table({})
    assert policy_versions(legacy) == {"scoring": 1, "validation": 2, "complexity": 2}
    assert policy_versions(POLICY) == {"scoring": 2, "validation": 3, "complexity": 2, "training": 1}


def test_population_gradient_matches_sequential_with_weighted_support(xor_adapter, linear_genome, solving_genome):
    import random

    from versal.evolution.train import gradient, gradient_batched

    # Repeat only one class so this is a weighted-objective check, not a balanced
    # XOR case whose weights would reduce to ordinary BCE.
    original = xor_adapter.encoded
    data, descriptor = original.support_input
    labels, mask, target_descriptor = original.support_target
    indices = torch.tensor([0, 0, 0, 0, 1, 2, 3])
    encoded = replace(original, support_input=(data[indices], descriptor), support_target=(labels[indices], None, target_descriptor), learning_policy=POLICY)
    genomes = [linear_genome.clone(), solving_genome.clone()]
    sequential = [gradient(g, xor_adapter.decode(g), encoded, rng=random.Random(1), steps=3, lr=0.01, writeback=True) for g in genomes]
    batched = gradient_batched(genomes, [xor_adapter.decode(g) for g in genomes], encoded, rng=random.Random(1), steps=3, lr=0.01, writeback=True, device="cpu")
    for (_, left), (_, right) in zip(sequential, batched):
        assert torch.allclose(left(data), right(data), atol=1e-6, rtol=1e-5)


def test_scoped_reuse_refits_validation_for_the_receiving_support(tmp_path, monkeypatch):
    import random

    from versal.evolution.composition import CompositionGenome
    from versal.evolution.genome import genome_to_dict
    from versal.evolution.init import minimal
    from versal.evolution.loop import AssessedComposition
    from versal.library import MODULE, task_io
    from versal.orchestrator import comp_task_spec

    owner = _orchestrator(
        tmp_path, table=_policy(search_metric="support_quality", accept_metric="support_quality", scoring_version=2, scoped_acceptance=True, cross_validation={"enabled": True})
    )
    task = categorical_task([0, 2, 3] * 10)
    key = owner.library.add(
        entry_type=MODULE,
        payload=genome_to_dict(minimal(1, 4, rng=random.Random(1))),
        io=task_io(task),
        provenance={"acceptance_scope": "observed_labels", "observed_labels": [0, 1, 2], "validation_status": "passed", "policy_versions": owner.policy_versions},
    )
    encoded = shaped([[0], [2], [3]] * 10, ValueType.CATEGORICAL, classes=4)
    evidence = metrics(encoded, F.one_hot(encoded.support_target[0].long(), 4).float() * 10)
    monkeypatch.setattr(owner, "_quick_assessment", lambda *args: AssessedComposition(CompositionGenome(), evidence, 0, None))
    seen = []

    def validate(candidate, receiving_task):
        seen.append(receiving_task)
        candidate.validation_status = "failed" if len(seen) == 1 else "passed"
        return candidate

    monkeypatch.setattr(owner, "_cross_validate_result", validate)
    with use_policy(POLICY):
        spec = comp_task_spec(task, include_query=False)
        assert owner._lookup(task, spec) is None
        hit = owner._lookup(task, spec)
    assert seen == [task, task]
    assert hit is not None and hit.acceptance_scope == "observed_labels" and hit.observed_labels == [0, 2, 3]
    assert owner.library.load(key).provenance["observed_labels"] == [0, 1, 2]

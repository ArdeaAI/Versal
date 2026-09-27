import io
import json
import random
import zipfile
from array import array

import numpy as np
import pytest
import torch

from tests.test_interleaved import _multichannel_temporal_task, _policy
from tests.test_orchestrator import _orchestrator
from versal.compact_state import read_archive, read_document, write_document
from versal.evaluation_evidence import evaluation_valid, fitness_order
from versal.evolution.composition import CompMutationContext, RefSpec, add_module_node, minimal_composition
from versal.evolution.evolver import Assessed
from versal.evolution.genome import InnovationTracker, genome_to_dict
from versal.interleaved import TaskSearchState
from versal.library import MODULE, task_io
from versal.orchestrator import comp_task_spec
from versal.quality_reporting import quality_evidence
from versal.reporting import build_run_report, write_run_report
from versal.strategy_common import StrategyResult
from versal.strategy_direct import DirectStrategy
from versal.strategy_sessions import CompositionSession, DirectSession, assessed_order, restore_tensor, tensor_state
from versal.utils.lifecycle import Lifecycle


def test_invalid_candidates_never_beat_negative_quality(tmp_path, linear_genome, xor_task):
    owner = _orchestrator(tmp_path, table=_policy(evolve=["direct"], search_metric="support_quality", accept_metric="support_quality"))
    valid = Assessed(linear_genome, {"support_quality": -6e11, "support_quality_defined": 1.0}, -6e11, None)
    failed = Assessed(linear_genome, {"support_accuracy": 0.0, "decode_failed": 1.0}, -1e9, None)
    assert fitness_order(valid) > fitness_order(failed)
    assert assessed_order(valid, owner._runtime()) > assessed_order(failed, owner._runtime())
    assert not StrategyResult("direct", 0.0, 1, champion_genome=linear_genome, champion_metrics=failed.metrics).has_report_candidate
    assert not StrategyResult("direct", 1.0, 1, champion_genome=linear_genome).has_admissible_champion
    assert owner.search is not None
    key = owner.library.add(entry_type=MODULE, payload=genome_to_dict(linear_genome), io=task_io(xor_task), provenance={})
    record = {"key": key, "strategy": "direct", "metric": 0.0, "metrics": failed.metrics, "validation_status": "not_run", "validation_metrics": {}}
    identity = owner.search.identity(xor_task)
    owner.search._save(identity, TaskSearchState(frontier={"direct": record}, incumbent=record))
    result = owner.search.run(xor_task, comp_task_spec(xor_task, include_query=False), 0)
    assert not result.has_report_candidate
    assert owner.search._load(identity).frontier == {}


def test_undefined_coverage_remains_provisional_but_invalid_predictions_do_not(tmp_path):
    owner = _orchestrator(tmp_path, table=_policy(search_metric="support_quality", accept_metric="support_quality"))
    metrics = {"support_quality": 1.0, "support_quality_defined": 0.0, "support_quality_status": 1.0}
    assert evaluation_valid(metrics)
    assert not owner._accepts_metrics(metrics)
    assert not evaluation_valid(metrics | {"support_score_stat_invalid_prediction": 1.0})
    assert not evaluation_valid(metrics | {"support_loss": float("nan")})


def test_temporal_seeds_use_per_step_ports_and_restore_rejects_flat_seed(tmp_path):
    task = _multichannel_temporal_task(steps=8, time_first=True, sequence_output=False)
    owner = _orchestrator(tmp_path, table=_policy(evolve=["direct"], direct={"pop_size": 4}))
    strategy = dict(owner.strategies)["direct"]
    assert isinstance(strategy, DirectStrategy)
    spec = comp_task_spec(task, include_query=False)
    session = DirectSession(strategy, task, spec, seed=7)
    runtime = owner._runtime()
    session._initialize(runtime)
    flat = strategy.evolver.init_op(spec.n_inputs, session.adapter.n_outputs, rng=random.Random(1))
    per_step = strategy.evolver.init_op(session.adapter.n_inputs, session.adapter.n_outputs, rng=random.Random(2))
    for genome in (flat, per_step):
        session.offer(owner.library.add(entry_type=MODULE, payload=genome_to_dict(genome), io=task_io(task), provenance={}))
    seeds = session._seeds(runtime, InnovationTracker.from_genomes([]))
    assert len(seeds) == 1 and len(seeds[0].input_ids) == 4
    saved = session.state_dict()
    saved.update(population=[{"genome": genome_to_dict(flat), "metrics": {"support_accuracy": 1.0}, "fitness": 1.0}], innovations=InnovationTracker.from_genomes([flat]).to_dict())
    restored = DirectSession(strategy, task, spec, seed=7, saved=saved)
    restored._initialize(runtime)
    assert restored.state is not None and not evaluation_valid(restored.state.population[0].metrics)


def test_npz_arrays_are_standard_exact_and_json_size_is_bounded(tmp_path):
    sizes = []
    for count in (64, 100_000):
        tensor = torch.arange(count, dtype=torch.float32).reshape(2, -1)
        payload = {"state": {"optimizer": tensor_state(tensor), "glue": array("f", [0.125] * count), "unavailable_loss": float("inf")}}
        path = tmp_path / f"state_{count}.json"
        write_document(path, payload, ("state",))
        metadata = json.loads(path.read_text(), parse_constant=lambda value: pytest.fail(f"nonstandard JSON constant {value}"))
        sizes.append(path.stat().st_size)
        with np.load(path.with_name(metadata["typed_state"]["file"]), allow_pickle=False) as arrays:
            optimizer = arrays[metadata["state"]["optimizer"]["bytes"]["$array"]]
            assert optimizer.shape == tensor.shape and optimizer.dtype == np.float32
            assert optimizer.tobytes() == tensor.numpy().tobytes()
            assert all(not arrays[name].dtype.hasobject for name in arrays.files)
        restored = read_document(path)
        assert torch.equal(restore_tensor(restored["state"]["optimizer"]), tensor)
        assert restored == payload
    assert max(sizes) < 2000 and abs(sizes[1] - sizes[0]) < 100


def test_legacy_embedded_manifest_and_atomic_replacement(tmp_path, monkeypatch):
    values = io.BytesIO()
    np.save(values, np.array([0.5, -2.0]), allow_pickle=False)
    legacy = tmp_path / "legacy.npz"
    with zipfile.ZipFile(legacy, "w") as archive:
        archive.writestr("arrays/0.npy", values.getvalue())
        archive.writestr("manifest.json", json.dumps({"storage_version": 1, "data": {"weights": {"$array": "arrays/0.npy"}}}))
    assert read_archive(legacy) == {"weights": [0.5, -2.0]}
    path = tmp_path / "state.json"
    old = {"state": tensor_state(torch.arange(64))}
    write_document(path, old, ("state",))
    import versal.compact_state as storage

    original = storage.os.replace

    def interrupt(source, target):
        if target == path:
            raise OSError("interrupted metadata commit")
        original(source, target)

    monkeypatch.setattr(storage.os, "replace", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        write_document(path, {"state": tensor_state(torch.arange(128))}, ("state",))
    assert read_document(path) == old


def test_mutation_refuses_wide_glue_before_allocation(monkeypatch):
    import versal.evolution.composition as composition

    tracker = InnovationTracker.from_genomes([])
    comp = minimal_composition([("x", 2)], "y", 1, tracker, random.Random(1))
    context = CompMutationContext(tracker, [RefSpec("library:wide", 10_000_000, 3)], allow_glue=lambda values: values < 100)
    monkeypatch.setattr(composition, "_random_glue", lambda *args, **kwargs: pytest.fail("allocated before guard"))
    assert add_module_node(comp, context, rng=random.Random(1), prob=1.0) is comp


def test_composition_assesses_before_allocating_next_candidate(tmp_path, xor_task, monkeypatch):
    import versal.strategy_sessions as sessions

    owner = _orchestrator(tmp_path, table=_policy(evolve=["composition"]))
    loop = owner.loop
    loop.comp_pop_size = 4
    loop.evolver.assessment_batch_size = 2
    session = CompositionSession(dict(owner.strategies)["composition"], xor_task, comp_task_spec(xor_task, include_query=False), seed=7)
    events = []
    initial, assess = sessions.minimal_composition, loop.assess_composition

    def allocate(*args, **kwargs):
        events.append("allocate")
        return initial(*args, **kwargs)

    def evaluate(*args, **kwargs):
        events.append("assess")
        return assess(*args, **kwargs)

    monkeypatch.setattr(sessions, "minimal_composition", allocate)
    monkeypatch.setattr(loop, "assess_composition", evaluate)
    session.advance(owner._runtime())
    assert events == ["allocate", "assess", "allocate", "assess"]
    assert session.work is not None and len(session.work["assessed"]) == 2


def test_spatial_wrapper_remains_usable_when_dense_initialization_is_refused(tmp_path, monkeypatch):
    import versal.strategy_sessions as sessions
    from tests.test_spatial_recipe import recipe, task

    value = task()
    owner = _orchestrator(tmp_path, table=_policy(evolve=["composition"]))
    owner.loop.max_initial_glue_values = 1
    key = owner.library.add(entry_type=MODULE, payload=genome_to_dict(recipe(value)), io=task_io(value), provenance={})
    spec = comp_task_spec(value, include_query=False)
    session = CompositionSession(dict(owner.strategies)["composition"], value, spec, seed=7)
    session.offer(key)
    runtime = owner._runtime()
    assert session.ready(runtime)
    monkeypatch.setattr(sessions, "minimal_composition", lambda *args, **kwargs: pytest.fail("oversized initial allocation"))
    result = session.advance(runtime)
    assert result.has_admissible_champion
    assert result.champion_comp is not None
    assert f"library:{key}" in result.champion_comp.comp.refs()
    assert all(edge.port_map is not None and len(edge.glue) == 0 for edge in result.champion_comp.comp.edges)
    assert result.resource_metrics["composition_resource_refusals"] > 0
    assert session.ready(runtime)  # compact seeds can continue evolving after the dense refusal


def test_extremely_negative_quality_is_finite_evidence_not_a_failure_zero():
    from versal.scoring import metrics_from_stats

    metrics = metrics_from_stats({"kind": 5.0, "valid": 1.0, "error": 1e40, "baseline_error": 1.0}, "support")
    assert metrics["support_quality"] == -1e40
    assert metrics["support_quality_defined"] == 1
    assert evaluation_valid(metrics)


def test_nested_lifecycle_timings_reconcile_and_include_exceptions():
    now = [0.0]
    timer = Lifecycle(lambda: now[0])
    with timer.measure("search"):
        now[0] = 2
        with timer.measure("validation"):
            now[0] = 5
        now[0] = 7
        with pytest.raises(ValueError), timer.measure("search_state_save"):
            now[0] = 11
            raise ValueError("save interrupted")
        now[0] = 12
    assert timer.seconds == {"validation": 3, "search_state_save": 4, "search": 5}
    assert sum(timer.seconds.values()) == 12


def test_report_leads_with_quality_and_counts_actual_strategy_work(tmp_path):
    def row(name, kind, value, defined, accuracy):
        metrics = {"query_quality": value, "query_quality_defined": float(defined), "query_quality_status": 0 if defined else 1, "query_score_stat_kind": kind}
        return {
            "task": name,
            "rung": 1,
            "outcome": "failed",
            "generations": 3,
            "query_accuracy": accuracy,
            "query_status": "evaluated",
            "quality": {"query": quality_evidence(metrics, "query")},
            "task_metrics": metrics,
            "strategy_work": {"direct": {"generations": 2, "preparation_steps": 4}, "spatial": {"generations": 1}},
            "validation_status": "failed",
            "validation_metrics": {"cv_quality": 0.0},
            "strategy_evidence": {"routed": {"latest": {"strategy_metrics": {"router_score": 1.0, "distilled_score": 0.0}}}},
        }

    records = [row("sparse", 2, 0.083, True, 0.983), row("incomplete", 3, 0.5, False, 1.0), row("negative", 5, -12.0, True, 0.0)]
    (tmp_path / "run_summary.json").write_text(json.dumps({"tasks": records, "generations_run": 1, "rungs": [1]}))
    report = build_run_report(tmp_path)
    assert report["quality"]["held_out_query_count"] == 3
    assert report["quality"]["query_defined_count"] == 2
    assert report["quality"]["query_metric_groups"]["multilabel_micro_f1@legacy"]["mean"] == 0.083
    assert report["quality"]["query_metric_groups"]["baseline_relative_quality@legacy"]["mean"] == -12.0
    assert report["rungs"][0]["quality_mean"] is None
    assert report["run"]["generations"] == 9 and report["run"]["preparation_steps"] == 12
    assert report["task_evidence"][0]["strategies"]["routed"]["latest"]["strategy_metrics"]["distilled_score"] == 0
    write_run_report(tmp_path)
    assert "multilabel_micro_f1" in (tmp_path / "run_report.md").read_text()

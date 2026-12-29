import json

import numpy as np
import pytest

from tests.test_interleaved import _policy
from tests.test_orchestrator import _orchestrator
from versal.compact_state import read_document, write_archive, write_document
from versal.evolution.genome import Genome
from versal.reporting import build_run_report
from versal.strategy_direct import DirectStrategy
from versal.strategy_sessions import DirectSession


def records(count):
    return [
        {
            "id": index,
            "activation": "sin",
            "weight": -0.0 if index == 0 else float(index) / 7,
            "enabled": index % 2 == 0,
            "coords": [float(index), 0.25],
            **({"macro_ref": None} if index % 3 else {}),
        }
        for index in range(count)
    ]


def test_record_tables_are_standard_structured_arrays_and_round_trip_exactly(tmp_path):
    value = {"genomes": {"nodes": records(20000)}}
    path = tmp_path / "state.json"
    stats = write_archive(path, value)
    metadata = json.loads(path.read_text())
    ref = metadata["genomes"]["nodes"]
    with np.load(path.parent / "arrays" / ref["file"], allow_pickle=False) as archive:
        array = archive[ref["$array"]]
        assert array.dtype.names and {"id", "activation", "weight", "coords"} <= set(array.dtype.names)
        assert not array.dtype.hasobject
        assert array["weight"].dtype == np.float64
        assert np.signbit(array["weight"][0])
    assert read_document(path) == value
    assert stats["record_rows"] == 20000 and stats["metadata_bytes"] < 2000


def test_unchanged_large_arrays_are_reused_across_immutable_snapshots(tmp_path):
    values = np.arange(200_000, dtype=np.float64)
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    write_archive(first, {"optimizer": values, "generation": 1})
    original = first.read_bytes()
    stats = write_archive(second, {"optimizer": values.copy(), "generation": 2})
    assert len(list((tmp_path / "arrays").glob("*.npz"))) == 1
    assert stats["reused_array_bytes"] == values.nbytes
    assert first.read_bytes() == original
    assert np.array_equal(read_document(first)["optimizer"], values)
    assert np.array_equal(read_document(second)["optimizer"], values)
    blob = next((tmp_path / "arrays").glob("*.npz"))
    blob.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        read_document(first)


def test_cancelled_record_packing_preserves_previous_committed_state(tmp_path):
    path = tmp_path / "state.json"
    old = {"state": {"nodes": records(64)}}
    write_document(path, old, ("state",))
    calls = 0

    def stop():
        nonlocal calls
        calls += 1
        return calls >= 5

    with pytest.raises(TimeoutError, match="cancelled"):
        write_document(path, {"state": {"nodes": records(5000)}}, ("state",), should_stop=stop)
    assert read_document(path) == old


def test_direct_initialization_assesses_each_candidate_and_keeps_native_work(tmp_path, xor_task, monkeypatch):
    owner = _orchestrator(tmp_path, table=_policy(evolve=["direct"], direct={"pop_size": 4, "train": {"kind": "gradient", "steps": 1}}))
    from versal.orchestrator import comp_task_spec

    strategy = dict(owner.strategies)["direct"]
    assert isinstance(strategy, DirectStrategy)
    session = DirectSession(strategy, xor_task, comp_task_spec(xor_task, include_query=False), seed=7)
    events = []
    initial, assess = session._initial_genome, strategy.evolver.assess_many

    def allocate():
        events.append("allocate")
        return initial()

    def evaluate(*args, **kwargs):
        events.append("assess")
        return assess(*args, **kwargs)

    monkeypatch.setattr(session, "_initial_genome", allocate)
    monkeypatch.setattr(strategy.evolver, "assess_many", evaluate)
    for _ in range(2):
        result = session.advance(owner._runtime())
        assert result.generations_used == 0 and result.has_report_candidate
    assert events == ["allocate", "assess", "allocate", "assess"]
    assert session.work is not None
    assert isinstance(session.work["assessed"][0].genome, Genome)
    assert session.work["genomes"] == []


def test_partial_initial_population_can_publish_a_verified_candidate(tmp_path, xor_task, solving_genome, monkeypatch):
    owner = _orchestrator(
        tmp_path,
        table=_policy(
            evolve=["direct"],
            budgets={"depth0": 1},
            refine={"enabled": True, "budget_k": 0},
            direct={"pop_size": 8, "train": {"kind": "gradient", "steps": 0}},
            cross_validation={"enabled": True},
        ),
    )
    monkeypatch.setattr(DirectSession, "_initial_genome", lambda self: solving_genome.clone())
    solution = owner.solve(xor_task)
    assert solution is not None and solution.key is not None
    assert owner.attempts[-1].generations == 0
    assert owner.attempts[-1].validation_status == "exhaustive"
    assert owner.search is not None
    state = owner.search._load(owner.search.identity(xor_task))
    assert state.sessions["direct"]["population"] == []
    assert len(state.sessions["direct"]["work"]["assessed"]) == 1


def test_report_counts_pending_validation_elsewhere_and_nonwinning_distillation(tmp_path):
    quality = {"name": "multilabel_micro_f1", "value": 0.01, "defined": True, "status": "defined", "policy_version": 2, "baseline": 0, "gain_over_baseline": 0.01}
    row = {
        "task": "a",
        "rung": 1,
        "outcome": "failed",
        "completion_status": "completed",
        "support_accuracy": 1,
        "support_status": "evaluated",
        "query_accuracy": 0.99,
        "query_status": "evaluated",
        "quality": {"query": quality},
        "validation_status": "not_run",
        "strategy": "direct",
        "strategy_evidence": {
            "routed": {
                "distillation_events": [{"distillation_succeeded": 1, "distilled_score": 0.98}],
                "validation_events": [{"candidate_id": "other", "validation_status": "failed", "validation_metrics": {"cv_quality": 0.6}}],
            },
            "grammar": {"compilation": {"grammar_compiled": 8, "grammar_task_incompatible": 8}},
        },
    }
    pending = {"task": "b", "rung": 2, "outcome": "failed", "completion_status": "pending"}
    (tmp_path / "run_summary.json").write_text(json.dumps({"tasks": [row, pending], "tasks_attempted": 2, "pending_task": {"index": 1}}))
    report = build_run_report(tmp_path)
    assert report["run"]["tasks_completed"] == 1 and report["run"]["tasks_pending"] == 1
    assert report["run"]["query_evaluated"] == 1
    assert report["quality"]["validation_statuses"] == {"not_run": 2}
    assert report["quality"]["task_validation_event_statuses"] == {"failed": 1}
    assert report["behavior"]["routed_distilled_count"] == 1
    assert report["behavior"]["grammar_compilation"]["grammar_task_incompatible"] == 8
    assert "0.0100" in report["rungs"][0]["summary"] and "0.9900" not in report["rungs"][0]["summary"]

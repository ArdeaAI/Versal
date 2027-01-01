import hashlib
import json
import random
from dataclasses import replace

import pytest

from versal.checkpoint import deserialize_rng, read_checkpoint, serialize_rng, write_checkpoint
from versal.compact_state import file_digest, read_archive, read_document, write_archive
from versal.evolution.composition import CompEdgeGene, CompNodeGene, CompNodeKind, CompositionGenome, comp_to_dict
from versal.evolution.genome import Genome, MacroGene, NodeGene, NodeKind, genome_from_dict, genome_to_dict
from versal.library import COMPOSITION, MODULE, ModuleLibrary, payload_parameter_count, scalar_shell_complexity
from versal.provenance import FoldLibrary, training_fingerprints
from versal.utils.config import Config
from versal.utils.run_budget import RunBudget


def test_compact_checkpoint_preserves_values_rng_and_legacy(tmp_path):
    rng = random.Random(13)
    rng.gauss(0, 1)
    payload = {
        "rng": serialize_rng(rng),
        "loop_state": {"rows": [{"id": i, "weight": float(i) / 13, "enabled": bool(i % 2)} for i in range(100)]},
        "torch_rng": list(range(256)),
        "task_cursor": 3,
    }
    path = write_checkpoint(tmp_path, payload)
    assert "typed_state" in json.loads(path.read_text())
    restored = read_checkpoint(tmp_path)
    assert restored == payload
    assert deserialize_rng(restored["rng"]).gauss(0, 1) == rng.gauss(0, 1)
    archive = tmp_path / "roundtrip.json"
    write_archive(archive, payload)
    digest = file_digest(archive)
    write_archive(archive, payload)
    assert file_digest(archive) == digest
    assert read_archive(archive) == payload
    path.write_text(json.dumps(payload))
    assert read_checkpoint(tmp_path) == payload


def test_typed_checkpoint_detects_corruption(tmp_path):
    path = write_checkpoint(tmp_path, {"loop_state": {"weights": [0.0] * 100}})
    record = json.loads(path.read_text())["typed_state"]
    path.with_name(record["file"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        read_document(path)


def test_fold_library_resets_nested_exposed_and_unknown_weights_without_writes(tmp_path, solving_genome, xor_task):
    library = ModuleLibrary(tmp_path / "library")
    io = {"inputs": [{"signature": "ANY", "width": 2}], "output": {"signature": "ANY", "width": 1}}
    payload = genome_to_dict(solving_genome)
    exposed = library.add(
        entry_type=MODULE, payload=payload, io=io, provenance={"training_fingerprints": training_fingerprints(xor_task.support), "training_provenance_complete": True}
    )
    independent_genome = solving_genome.clone()
    independent_genome.connections = [replace(edge, weight=edge.weight + 0.123) for edge in solving_genome.connections]
    independent = library.add(
        entry_type=MODULE, payload=genome_to_dict(independent_genome), io=io, provenance={"training_fingerprints": ["independent-data"], "training_provenance_complete": True}
    )
    unknown_genome = solving_genome.clone()
    unknown_genome.connections = [replace(edge, weight=edge.weight - 0.456) for edge in solving_genome.connections]
    unknown = library.add(entry_type=MODULE, payload=genome_to_dict(unknown_genome), io=io, provenance={})
    nested = Genome(
        {0: NodeGene(0, NodeKind.INPUT, "identity"), 1: NodeGene(1, NodeKind.INPUT, "identity"), 2: NodeGene(2, NodeKind.OUTPUT, "identity")},
        [],
        [MacroGene(f"library:{exposed}", (0, 1), (2,), 33, False)],
    )
    wrapper = library.add(entry_type=MODULE, payload=genome_to_dict(nested), io=io, provenance={})
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in library.root.rglob("*") if path.is_file()}
    private = FoldLibrary(library, [xor_task.support[0]], 7)
    outer = private.load(wrapper)
    assert not outer.weights_frozen
    assert genome_from_dict(outer.payload).macros[0].trainable
    assert private.load(exposed).payload != library.load(exposed).payload
    assert private.load(unknown).payload != library.load(unknown).payload
    assert private.load(independent).payload == library.load(independent).payload
    assert private.load(independent).weights_frozen
    assert before == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in library.root.rglob("*") if path.is_file()}
    assert private.load(exposed).payload == FoldLibrary(library, [xor_task.support[0]], 7).load(exposed).payload


def test_low_rank_glue_is_priced_as_its_scalar_graph():
    nodes = {0: CompNodeGene(0, CompNodeKind.INPUT, "x", 0, 2), 1: CompNodeGene(1, CompNodeKind.OUTPUT, "y", 3, 0)}
    comp = CompositionGenome(nodes, [CompEdgeGene(0, 1, True, 0, tuple([0.1] * 10), glue_rank=2)])
    payload = comp_to_dict(comp)
    # Two factor nodes and (2 * 2 + 2 * 3) scalar connections.
    assert scalar_shell_complexity(COMPOSITION, payload) == 12
    assert payload_parameter_count(COMPOSITION, payload, None) == 10


def test_new_large_library_storage_roundtrips_without_migrating_legacy(tmp_path, solving_genome):
    library = ModuleLibrary(tmp_path / "library")
    io = {"inputs": [{"signature": "ANY", "width": 2}], "output": {"signature": "ANY", "width": 1}}
    genome = solving_genome.clone()
    genome.connections = [replace(genome.connections[0], innovation=i, weight=i / 13) for i in range(100)]
    key = library.add(entry_type=MODULE, payload=genome_to_dict(genome), io=io, provenance={})
    path = library.root / "entries" / f"{key}.json"
    assert "typed_state" in json.loads(path.read_text())
    assert ModuleLibrary(library.root).load(key).payload == genome_to_dict(genome)
    # A historical file can still be read and statistics updates keep it in its original format.
    path.write_text(json.dumps(library.load(key).to_dict()))
    restored = ModuleLibrary(library.root)
    restored.bump_stats(key, 1.0)
    restored.flush_stats()
    assert "typed_state" not in json.loads(path.read_text())


def test_review_hour_config_and_cooperative_budget():
    config = Config("configs/review_hour.toml").current
    assert config["max_run_seconds"] == 3600
    assert config["finalization_reserve_seconds"] == 120
    assert config["orchestrator"]["max_total_task_seconds"] == 90
    assert config["orchestrator"]["direct"]["train"]["steps"] == 40
    assert config["orchestrator"]["evolve"] == ["routed", "grammar", "spatial", "direct", "composition"]
    now, calls = [10.0], []
    budget = RunBudget(3600, 120, lambda: calls.append(True), clock=lambda: now[0])
    now[0] = 3489
    assert not budget.poll()
    now[0] = 3490
    assert budget.poll() and budget.poll()
    assert calls == [True]
    budget.close()


def test_time_limit_during_discovery_writes_a_resumable_checkpoint(tmp_path, monkeypatch, xor_task):
    import time

    from tests.test_hierarchical_loop import _config
    from versal.evolution.multitask import PoolReport, task_entry
    from versal.trials import orchestrated_trial

    config = _config()
    config.update(dataset="offline", n_samples=4, seed=0, live_status=False, max_run_seconds=3600, finalization_reserve_seconds=120)
    config["orchestrator"] = {"tasks": 1, "library_dir": str(tmp_path / "library"), "evolve": ["direct"]}
    config["schedule"] = {"kind": "round_robin", "rungs": [1], "tasks_per_rung": 1}
    monkeypatch.setattr(orchestrated_trial.results, "DEFAULT_ROOT", tmp_path / "results")
    trial = orchestrated_trial.OrchestratedTrial(config)

    def discovery(**kwargs):
        trial.run_budget.deadline = time.perf_counter() - 1
        trial.run_budget.poll()
        assert kwargs["cancelled"]()
        return PoolReport([task_entry(xor_task)], [], interrupted=True)

    monkeypatch.setattr(orchestrated_trial, "build_pool_report", discovery)
    result = trial.run()
    assert result["status"] == "time_limit"
    checkpoint = read_checkpoint(trial.run_dir)
    assert checkpoint["task_cursor"] == 0
    summary = json.loads((trial.run_dir / "run_summary.json").read_text())
    assert summary["status"] == "time_limit"
    assert summary["run_budget"]["cleanup_seconds"] >= 0
    assert summary["policy_versions"]["scoring"] == 1


def test_compact_storage_preserves_sparse_columns_and_canonical_order(tmp_path):
    rows = [{"id": i, "weight": i / 13, **({"tie": 0} if i % 2 else {})} for i in range(100)]
    path = tmp_path / "sparse.json"
    write_archive(path, {"rows": rows, "z": 3})
    digest = file_digest(path)
    assert read_archive(path) == {"rows": rows, "z": 3}
    write_archive(path, {"z": 3, "rows": [dict(reversed(list(row.items()))) for row in rows]})
    assert file_digest(path) == digest


def test_readmission_keeps_old_score_separate_from_current_policy(tmp_path, solving_genome):
    from versal.library import LIBRARY_ADMISSION
    from versal.scoring import POLICY_VERSIONS

    library = ModuleLibrary(tmp_path / "library")
    io = {"inputs": [{"signature": "ANY", "width": 2}], "output": {"signature": "ANY", "width": 1}}
    payload = genome_to_dict(solving_genome)
    key = library.add(entry_type=MODULE, payload=payload, io=io, provenance={"accepted_metric": 1.0, "validation_status": "passed"})
    evidence = {"accepted_metric": 0.75, "policy_versions": POLICY_VERSIONS, "validation_status": "failed"}
    policy = LIBRARY_ADMISSION.get("default")(per_signature_cap=1)
    assert policy(library, entry_type=MODULE, io=io, provenance=evidence).admit
    library.add(entry_type=MODULE, payload=payload, io=io, provenance=evidence)
    summary = library.summary(key)
    assert summary is not None and summary["accepted_metric"] == 0.75
    entry = library.load(key)
    assert entry.provenance["accepted_metric"] == 0.75
    assert entry.provenance["policy_history"][0]["accepted_metric"] == 1.0
    assert entry.provenance["validation_status"] == "failed"


def test_time_limit_retries_the_inflight_task_on_resume(tmp_path, monkeypatch, xor_task):
    import time

    from tests.test_hierarchical_loop import _config
    from versal.evolution.multitask import PoolReport, task_entry
    from versal.orchestrator import Attempt
    from versal.trials import orchestrated_trial

    config = _config()
    config.update(dataset="offline", n_samples=4, seed=0, live_status=False, max_run_seconds=3600, finalization_reserve_seconds=120)
    config["orchestrator"] = {"tasks": 2, "library_dir": str(tmp_path / "library"), "evolve": ["direct"]}
    config["schedule"] = {"kind": "round_robin", "rungs": [1], "tasks_per_rung": 2}
    second = replace(xor_task, meta=replace(xor_task.meta, name="second-task"))
    entries = [task_entry(xor_task), task_entry(second)]
    monkeypatch.setattr(orchestrated_trial.results, "DEFAULT_ROOT", tmp_path / "results")
    monkeypatch.setattr(orchestrated_trial, "build_pool_report", lambda **kwargs: PoolReport(entries, []))
    seen = []

    def solve(owner, task, depth=0):
        seen.append(task.meta.name)
        owner.attempts.append(Attempt(task=task.meta.name, depth=0, outcome="failed", metric=0.0, generations=0))
        if len(seen) == 1:
            owner.proctor.run_budget.deadline = time.perf_counter() - 1
            owner.proctor.run_budget.poll()
        return None

    monkeypatch.setattr(orchestrated_trial.Orchestrator, "solve", solve)
    trial = orchestrated_trial.OrchestratedTrial(config)
    assert trial.run()["status"] == "time_limit"
    checkpoint = read_checkpoint(trial.run_dir)
    assert checkpoint["pending_task"] == {"index": 0, "cursor": 0}
    resumed = orchestrated_trial.OrchestratedTrial({**config, "resume": str(trial.run_dir)})
    assert resumed.run()["status"] == "done"
    assert seen == [xor_task.meta.name, xor_task.meta.name, second.meta.name]
    assert read_checkpoint(trial.run_dir).get("pending_task") is None


def test_parameter_cost_distinguishes_ties_and_repeated_macro_instances(tmp_path, solving_genome):
    library = ModuleLibrary(tmp_path / "library")
    genome = solving_genome.clone()
    genome.connections = [replace(edge, tie_group=0) for edge in genome.connections]
    assert payload_parameter_count(MODULE, genome_to_dict(genome), library) == 1
    io = {"inputs": [{"signature": "ANY", "width": 2}], "output": {"signature": "ANY", "width": 1}}
    key = library.add(entry_type=MODULE, payload=genome_to_dict(genome), io=io, provenance={})
    wrapper = Genome(dict(genome.nodes), [], [MacroGene(f"library:{key}", (0, 1), (2,), i, False) for i in range(2)])
    assert payload_parameter_count(MODULE, genome_to_dict(wrapper), library) == 2


def test_inlined_weight_history_remains_exposed_across_tasks_and_restarts(tmp_path, solving_genome, xor_task):
    library = ModuleLibrary(tmp_path / "library")
    old_examples = training_fingerprints(xor_task.support)
    library.record_training(old_examples)
    library.record_training(["new-task-example"])
    library.training_fingerprints = ["new-task-example"]
    io = {"inputs": [{"signature": "ANY", "width": 2}], "output": {"signature": "ANY", "width": 1}}
    key = library.add(entry_type=MODULE, payload=genome_to_dict(solving_genome), io=io, provenance={})
    restored = ModuleLibrary(library.root)
    entry = restored.load(key)
    assert entry.provenance["training_fingerprints"] == ["new-task-example"]
    exposure, complete = restored.training_exposure(entry.provenance)
    assert complete and set(old_examples) <= exposure
    assert FoldLibrary(restored, [xor_task.support[0]], 7).needs_refit(key)
    # Later history does not falsely claim an old entry was trained on future examples.
    restored.record_training(["future-example"])
    assert "future-example" not in restored.training_exposure(entry.provenance)[0]
    damaged = dict(entry.provenance, training_history={"count": 999999, "sha256": "missing"})
    assert not restored.training_exposure(damaged)[1]

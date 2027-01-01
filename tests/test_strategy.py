"""Evolve strategies: ordering and budget carry, B4 champion verification, direct mode, temporal."""

import random
from dataclasses import replace as gene_replace
from pathlib import Path
from typing import cast

from tests.test_hierarchical_loop import _config as _loop_config
from tests.test_hierarchical_loop import _live_comp, _spec
from tests.test_orchestrator import _orchestrator
from versal.dataset.icarus import Task
from versal.evolution.evolver import Evolver
from versal.evolution.genome import InnovationTracker, genome_to_dict
from versal.evolution.loop import AssessedComposition, CompTaskSpec, HierarchicalLoop, HierarchicalState
from versal.evolution.registry import build_loop
from versal.library import MODULE, ModuleLibrary, task_io
from versal.strategy import EVOLVE_STRATEGY, CompositionStrategy, GrammarStrategy, StrategyPreflight, StrategyResult, StrategyRuntime
from versal.substrate import SubstrateModule


def test_strategy_facade_reexports_implementation_types() -> None:
    from versal.strategy import DirectStrategy, FieldStrategy
    from versal.strategy_composition import CompositionStrategy as CompositionImplementation
    from versal.strategy_direct import DirectStrategy as DirectImplementation
    from versal.strategy_field import FieldStrategy as FieldImplementation
    from versal.strategy_grammar import GrammarStrategy as GrammarImplementation

    assert CompositionStrategy is CompositionImplementation
    assert DirectStrategy is DirectImplementation
    assert FieldStrategy is FieldImplementation
    assert GrammarStrategy is GrammarImplementation


def _runtime_for(loop: HierarchicalLoop, state: HierarchicalState, threshold: float) -> StrategyRuntime:
    from versal.library import ModuleLibrary

    library = loop.library if loop.library is not None else ModuleLibrary("/tmp/claude/unused_strategy_test_lib")
    return StrategyRuntime(
        loop=loop,
        library=library,
        state=state,
        accept_threshold=threshold,
        metric_of=lambda item: float(item.metrics.get("support_accuracy", 0.0)),
        stall_factory=lambda budget: lambda generation, best: False,
    )


def test_verification_reassembles_against_current_state(xor_task: Task) -> None:
    """B4 regression: the admitted champion must carry CURRENT module weights, never stale ones."""
    loop = build_loop(_loop_config())
    state = loop.fresh_state(random.Random(0))
    state.comp_innovations = InnovationTracker(_next_node_id=100)
    spec = _spec(xor_task)
    species_id = sorted(state.species_champions)[0]
    best = loop.assess_composition(_live_comp(species_id, 2, 1), spec, state, train=False)
    assert best.net is not None
    stale = dict(best.net.inner_modules[f"live:{species_id}"].export_weights())

    # The world moves on after run_task returns: the champion genome gets new weights.
    moved = state.species_champions[species_id].clone()
    moved.connections = [gene_replace(conn, weight=conn.weight + 1.0) for conn in moved.connections]
    state.species_champions[species_id] = moved

    fresh = CompositionStrategy()._verify(best, spec, _runtime_for(loop, state, threshold=2.0))
    assert fresh.net is not None
    fresh_weights = fresh.net.inner_modules[f"live:{species_id}"].export_weights()
    assert fresh_weights != stale
    expected = {(conn.in_id, conn.out_id, conn.recurrent): conn.weight for conn in moved.connections if conn.enabled}
    assert all(abs(fresh_weights[key] - expected[key]) < 1e-6 for key in fresh_weights)


def test_composition_timeout_retains_support_best_for_reporting(monkeypatch, xor_task: Task) -> None:
    loop = build_loop(_loop_config())
    state = loop.fresh_state(random.Random(0))
    state.comp_innovations = InnovationTracker(_next_node_id=100)
    spec = _spec(xor_task)
    species_id = sorted(state.species_champions)[0]
    best = AssessedComposition(
        comp=_live_comp(species_id, 2, 1),
        metrics={"support_accuracy": 0.8},
        fitness=0.8,
        net=None,
    )
    runtime = _runtime_for(loop, state, threshold=0.95)
    runtime.deadline_exceeded = lambda: True
    monkeypatch.setattr(loop, "run_task", lambda *_args, **_kwargs: best)

    result = CompositionStrategy(blind_query=True)(xor_task, spec, runtime, budget=1)

    assert result.report_candidate_comp is best
    assert result.champion_comp is None
    assert result.has_report_candidate
    assert not result.has_admissible_champion


def test_composition_verification_timeout_retains_support_best_for_reporting(monkeypatch, xor_task: Task) -> None:
    from versal.evolution.composition import ComposedNet

    loop = build_loop(_loop_config())
    state = loop.fresh_state(random.Random(0))
    state.comp_innovations = InnovationTracker(_next_node_id=100)
    spec = _spec(xor_task)
    species_id = sorted(state.species_champions)[0]
    best = AssessedComposition(
        comp=_live_comp(species_id, 2, 1),
        metrics={"support_accuracy": 0.8},
        fitness=0.8,
        net=cast(ComposedNet, object()),
    )
    runtime = _runtime_for(loop, state, threshold=0.95)
    monkeypatch.setattr(loop, "run_task", lambda *_args, **_kwargs: best)
    monkeypatch.setattr(loop, "assess_composition", lambda *_args, **_kwargs: (_ for _ in ()).throw(TimeoutError))

    result = CompositionStrategy(blind_query=True)(xor_task, spec, runtime, budget=1)

    assert result.report_candidate_comp is best
    assert result.champion_comp is None
    assert result.has_report_candidate
    assert not result.has_admissible_champion


def test_field_strategy_runs_compact_program_and_defers_blind_query(monkeypatch, tmp_path: Path) -> None:
    from tests.test_field import _task
    from versal import field as field_module
    from versal.strategy import FieldStrategy

    splits: list[str] = []
    original_evaluate = field_module.evaluate_field_module

    def track_split(*args, **kwargs):
        splits.append(kwargs.get("split", "support"))
        return original_evaluate(*args, **kwargs)

    monkeypatch.setattr(field_module, "evaluate_field_module", track_split)

    config = _loop_config()
    config["orchestrator"] = {
        "blind_query": True,
        "field": {
            "pop_size": 2,
            "elitism": 1,
            "train_sites": 8,
            "audit_sites": 8,
            "verify_top_k": 1,
            "train": {"kind": "gradient", "steps": 1, "lr": 0.01, "writeback": True},
            "evaluate": {"kind": "standard"},
        },
    }
    loop = build_loop(config)
    library = ModuleLibrary(tmp_path / "lib")
    loop.attach_library(library)
    state = loop.fresh_state(random.Random(0))
    strategy = EVOLVE_STRATEGY.get("field")(config)
    assert isinstance(strategy, FieldStrategy)
    result = strategy(_task(), _spec(_task()), _runtime_for(loop, state, threshold=2.0), budget=1)
    assert result.champion_genome is not None and result.field_template is not None
    assert result.champion_metrics["support_accuracy"] == result.champion_metrics["full_support_accuracy"]
    assert result.strategy_metrics["field_application_sites"] == 20.0
    assert result.report_metrics == {}
    assert "query" not in splits

    strategy.evaluate_report(result.champion_genome, _task(), result.field_template)
    assert splits.count("query") == 1


def test_field_strategy_warm_starts_from_compatible_library_entry(monkeypatch, tmp_path: Path) -> None:
    from tests.test_field import _task
    from versal.evolution.init import minimal
    from versal.field import field_contract, field_feature_width, field_payload

    task = _task()
    contract = field_contract(task)
    assert contract is not None
    config = _loop_config()
    config["orchestrator"] = {
        "field": {
            "pop_size": 2,
            "elitism": 1,
            "train_sites": 8,
            "audit_sites": 8,
            "verify_top_k": 1,
            "train": {"kind": "gradient", "steps": 1, "lr": 0.01, "writeback": True},
            "evaluate": {"kind": "standard"},
        }
    }
    loop = build_loop(config)
    library = ModuleLibrary(tmp_path / "lib")
    loop.attach_library(library)
    state = loop.fresh_state(random.Random(0))
    genome = minimal(field_feature_width(contract.input_channels), contract.output_channels, rng=random.Random(1))
    key = library.add(entry_type=MODULE, payload=field_payload(genome, contract), io=task_io(task), provenance={"accepted_metric": 1.0})
    entry = library.load(key)
    strategy = EVOLVE_STRATEGY.get("field")(config)
    original_seed_state = strategy.evolver.seed_state
    seeded = False

    def capture_seed_state(*args, **kwargs):
        nonlocal seeded
        seeded = kwargs.get("seeded_front") is not None
        return original_seed_state(*args, **kwargs)

    monkeypatch.setattr(strategy.evolver, "seed_state", capture_seed_state)
    result = strategy(task, _spec(task), _runtime_for(loop, state, threshold=2.0), budget=1, seed_entries=[entry])

    assert seeded is True
    assert result.strategy_metrics["field_seed_count"] == 1.0


def test_direct_report_evaluates_full_task_once_without_training_and_restores_deadline(monkeypatch, tmp_path: Path, xor_task: Task, solving_genome) -> None:
    from versal.strategy import DirectStrategy

    config = _loop_config()
    loop = build_loop(config)
    loop.attach_library(ModuleLibrary(tmp_path / "lib"))
    strategy = EVOLVE_STRATEGY.get("direct")(config)
    assert isinstance(strategy, DirectStrategy)
    previous_deadline = 123.0

    def previous_callback() -> bool:
        return True

    strategy.evolver.deadline = previous_deadline
    strategy.evolver.deadline_exceeded = previous_callback
    adapter_calls: list[bool] = []
    evaluation_calls = 0
    original_adapter = strategy._adapter
    original_evaluate_only = strategy.evolver.evaluate_only

    def adapter(task: Task, *, include_query: bool = True):
        adapter_calls.append(include_query)
        return original_adapter(task, include_query=include_query)

    def evaluate_only(genome, task_adapter):
        nonlocal evaluation_calls
        evaluation_calls += 1
        assert strategy.evolver.deadline is None
        assert strategy.evolver.deadline_exceeded is None
        return original_evaluate_only(genome, task_adapter)

    monkeypatch.setattr(strategy, "_adapter", adapter)
    monkeypatch.setattr(strategy.evolver, "evaluate_only", evaluate_only)
    monkeypatch.setattr(
        strategy.evolver,
        "train_op",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("report evaluation must not train")),
    )

    metrics = strategy.evaluate_report(solving_genome, xor_task)

    assert metrics["support_accuracy"] == 1.0
    assert metrics["query_accuracy"] == 1.0
    assert adapter_calls == [True]
    assert evaluation_calls == 1
    assert strategy.evolver.deadline == previous_deadline
    assert strategy.evolver.deadline_exceeded is previous_callback


def test_direct_blind_search_defers_query_evaluation_to_orchestrator(monkeypatch, tmp_path: Path, xor_task: Task, solving_genome) -> None:
    from types import SimpleNamespace

    from versal.evolution.evolver import Assessed
    from versal.strategy import DirectStrategy

    config = _loop_config()
    config["orchestrator"] = {"blind_query": True}
    loop = build_loop(config)
    loop.attach_library(ModuleLibrary(tmp_path / "lib"))
    runtime = _runtime_for(loop, loop.fresh_state(random.Random(0)), threshold=0.95)
    runtime.stall_factory = lambda _budget: lambda _generation, _best: True
    strategy = EVOLVE_STRATEGY.get("direct")(config)
    assert isinstance(strategy, DirectStrategy)
    best = Assessed(solving_genome, {"support_accuracy": 0.8}, 0.8, cast(SubstrateModule, object()))
    state = SimpleNamespace(population=[best], topology_exhausted=False)
    adapter_calls: list[bool] = []
    evaluation_calls = 0

    monkeypatch.setattr(strategy, "preflight", lambda _task, _runtime: StrategyPreflight(True, "explicit_flat"))
    monkeypatch.setattr(strategy, "_adapter", lambda _task, *, include_query=True: adapter_calls.append(include_query) or object())
    monkeypatch.setattr(strategy.evolver, "seed_state", lambda *_args, **_kwargs: state)

    def evaluate_only(genome, _adapter):
        nonlocal evaluation_calls
        evaluation_calls += 1
        return Assessed(genome, {"support_accuracy": 0.8}, 0.8, cast(SubstrateModule, object()))

    monkeypatch.setattr(strategy.evolver, "evaluate_only", evaluate_only)

    result = strategy(xor_task, _spec(xor_task), runtime, budget=1)

    assert result.report_metrics == {}
    assert adapter_calls == [False]
    assert evaluation_calls == 1


def test_field_report_decodes_payload_and_evaluates_query_without_training(tmp_path: Path) -> None:
    from tests.test_field import _task
    from versal.evolution.init import minimal
    from versal.field import field_contract, field_feature_width
    from versal.strategy import FieldStrategy

    config = _loop_config()
    loop = build_loop(config)
    library = ModuleLibrary(tmp_path / "lib")
    loop.attach_library(library)
    strategy = EVOLVE_STRATEGY.get("field")(config)
    assert isinstance(strategy, FieldStrategy)
    strategy.evolver.library = library
    task = _task(query_size=3)
    contract = field_contract(task)
    assert contract is not None
    genome = minimal(field_feature_width(contract.input_channels), contract.output_channels, rng=random.Random(0))

    metrics = strategy.evaluate_report(genome, task, contract.to_dict())

    assert {"query_accuracy", "query_loss", "query_sites", "query_quality", "query_quality_defined"} <= set(metrics)
    assert metrics["query_loss"] >= 0.0
    assert metrics["query_sites"] == 9.0


def test_field_report_decode_failure_is_evaluation_unavailable(monkeypatch, tmp_path: Path, solving_genome) -> None:
    from tests.test_field import _task
    from versal import field as field_module
    from versal.strategy import FieldStrategy

    config = _loop_config()
    loop = build_loop(config)
    loop.attach_library(ModuleLibrary(tmp_path / "lib"))
    strategy = EVOLVE_STRATEGY.get("field")(config)
    assert isinstance(strategy, FieldStrategy)

    def fail_decode(*_args, **_kwargs):
        raise ValueError("floored retained candidate")

    monkeypatch.setattr(field_module, "decode_field_payload", fail_decode)

    assert strategy.evaluate_report(solving_genome, _task(query_size=3), {"version": "field/local_multiscale_v1"}) == {}


def test_field_timeout_retains_population_best_as_report_only(monkeypatch, tmp_path: Path, solving_genome) -> None:
    from types import SimpleNamespace

    from tests.test_field import _task
    from versal import field as field_module
    from versal.evolution.evolver import Assessed
    from versal.strategy import FieldStrategy

    config = _loop_config()
    config["orchestrator"] = {"blind_query": True}
    loop = build_loop(config)
    loop.attach_library(ModuleLibrary(tmp_path / "lib"))
    runtime = _runtime_for(loop, loop.fresh_state(random.Random(0)), threshold=0.95)
    runtime.stall_factory = lambda _budget: lambda _generation, _best: True
    best_genome = solving_genome.clone()
    population = [
        Assessed(solving_genome.clone(), {"support_accuracy": 0.2, "sampled_support_accuracy": 0.2}, 0.2, cast(SubstrateModule, object())),
        Assessed(best_genome, {"support_accuracy": 0.8, "sampled_support_accuracy": 0.8}, 0.8, cast(SubstrateModule, object())),
    ]
    state = SimpleNamespace(population=population, topology_exhausted=False)
    evolver = SimpleNamespace(
        max_inline_depth=4,
        seed_state=lambda *_args, **_kwargs: state,
        advance=lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("stalled search must not advance")),
    )
    strategy = FieldStrategy(evolver=cast(Evolver, evolver), train_sites=8, audit_sites=8, verify_top_k=1, blind_query=True)
    monkeypatch.setattr(strategy, "preflight", lambda _task, _runtime: StrategyPreflight(True, "field_template"))
    monkeypatch.setattr(field_module, "encode_sites", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(field_module, "FieldAdapter", lambda *_args, **_kwargs: object())

    def time_out_full_verification(*_args, **_kwargs):
        raise TimeoutError

    monkeypatch.setattr(field_module, "evaluate_field_module", time_out_full_verification)
    task = _task()

    result = strategy(task, _spec(task), runtime, budget=1)

    assert result.report_candidate_genome is best_genome
    assert result.metric == 0.8
    assert result.champion_metrics == {"support_accuracy": 0.8, "sampled_support_accuracy": 0.8}
    assert result.report_attempted is False
    assert result.report_metrics == {}
    assert result.has_report_candidate
    assert not result.has_admissible_champion
    assert result.field_template is not None
    assert result.representation == "field/local_multiscale_v1"
    assert result.size_metrics["champion_nodes"] == float(len(best_genome.nodes))
    assert result.strategy_metrics["field_application_sites"] == 20.0
    orchestrator = _orchestrator(tmp_path / "orchestrator")
    assert not orchestrator._accepts_result(result)


def test_field_timeout_reports_current_population_best_instead_of_stale_verified_member(monkeypatch, tmp_path: Path, solving_genome) -> None:
    from types import SimpleNamespace

    from tests.test_field import _task
    from versal import field as field_module
    from versal.evolution.evolver import Assessed
    from versal.strategy import FieldStrategy

    config = _loop_config()
    config["orchestrator"] = {"blind_query": True}
    loop = build_loop(config)
    loop.attach_library(ModuleLibrary(tmp_path / "lib"))
    expired = False
    runtime = _runtime_for(loop, loop.fresh_state(random.Random(0)), threshold=0.95)
    runtime.deadline_exceeded = lambda: expired
    runtime.stall_factory = lambda _budget: lambda _generation, _best: False
    stale_genome = solving_genome.clone()
    current_best_genome = solving_genome.clone()
    stale = Assessed(stale_genome, {"support_accuracy": 0.4}, 0.4, cast(SubstrateModule, object()))
    current_best = Assessed(current_best_genome, {"support_accuracy": 0.8}, 0.8, cast(SubstrateModule, object()))
    state = SimpleNamespace(population=[stale], topology_exhausted=False)

    def advance(_state, _adapter) -> None:
        nonlocal expired
        state.population = [current_best]
        expired = True

    evolver = SimpleNamespace(max_inline_depth=4, seed_state=lambda *_args, **_kwargs: state, advance=advance)
    strategy = FieldStrategy(evolver=cast(Evolver, evolver), train_sites=8, audit_sites=8, verify_top_k=1, blind_query=True)
    monkeypatch.setattr(strategy, "preflight", lambda _task, _runtime: StrategyPreflight(True, "field_template"))
    monkeypatch.setattr(field_module, "encode_sites", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(field_module, "FieldAdapter", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(field_module, "evaluate_field_module", lambda *_args, **_kwargs: {"support_accuracy": 0.4, "support_loss": 0.6})
    task = _task()

    result = strategy(task, _spec(task), runtime, budget=2)

    assert result.report_candidate_genome is current_best_genome
    assert result.champion_genome is None
    assert result.metric == 0.8
    assert result.champion_metrics == {"support_accuracy": 0.8}


def test_composition_declines_oversized_initial_glue_before_run_task(monkeypatch, xor_task: Task) -> None:
    loop = build_loop(_loop_config())
    state = loop.fresh_state(random.Random(0))
    spec = _spec(xor_task)
    expected_values = spec.output_width + spec.n_inputs * spec.output_width
    loop.max_initial_glue_values = expected_values - 1
    assess_resources = loop.assess_glue_resources
    resource_devices: list[str | None] = []

    def capture_resources(*args, **kwargs):
        resource_devices.append(kwargs.get("device"))
        return assess_resources(*args, **kwargs)

    def unexpected_run(*_args, **_kwargs):
        raise AssertionError("the allocation guard must run before loop.run_task")

    monkeypatch.setattr(loop, "assess_glue_resources", capture_resources)
    monkeypatch.setattr(loop, "run_task", unexpected_run)
    result = CompositionStrategy()(xor_task, spec, _runtime_for(loop, state, threshold=0.95), budget=10)

    assert result.generations_used == 0
    assert result.champion_comp is None
    assert result.champion_metrics["declined_composition_glue_values"] == float(expected_values)
    assert result.resource_metrics["composition_resource_declined"] == 1.0
    assert resource_devices == ["cpu"]


def test_composition_glue_limit_builds_from_config() -> None:
    config = _loop_config()
    config["evolution"]["composition"]["max_initial_glue_values"] = 123
    assert build_loop(config).max_initial_glue_values == 123


def test_evolve_runs_strategies_in_order_with_budget_carry(tmp_path: Path, xor_task: Task) -> None:
    calls: list[tuple[str, int]] = []

    @EVOLVE_STRATEGY.register("stub_low")
    def _build_low(config: dict):
        def run(task, spec: CompTaskSpec, runtime, *, budget: int, seed_comps=None) -> StrategyResult:
            calls.append(("low", budget))
            return StrategyResult(strategy="stub_low", metric=0.1, generations_used=3)

        return run

    @EVOLVE_STRATEGY.register("stub_high")
    def _build_high(config: dict):
        def run(task, spec: CompTaskSpec, runtime, *, budget: int, seed_comps=None) -> StrategyResult:
            calls.append(("high", budget))
            from versal.evolution.composition import minimal_composition

            comp = minimal_composition(spec.input_specs, spec.output_ref, spec.output_width, runtime.state.comp_innovations, runtime.state.rng)
            champion = AssessedComposition(comp=comp, metrics={"query_accuracy": 1.0, "query_loss": 0.1, "support_accuracy": 1.0, "support_loss": 0.1}, fitness=1.0, net=None)
            return StrategyResult(strategy="stub_high", metric=1.0, generations_used=2, champion_comp=champion, champion_metrics=dict(champion.metrics))

        return run

    @EVOLVE_STRATEGY.register("stub_never")
    def _build_never(config: dict):
        def run(task, spec, runtime, *, budget, seed_comps=None) -> StrategyResult:
            raise AssertionError("first-success-wins must prevent this strategy from running")

        return run

    table = {"evolve": ["stub_low", "stub_high", "stub_never"], "evolve_budget": {"stub_low": 1.0, "stub_high": 1.0, "stub_never": 1.0}, "budgets": {"depth0": 9}, "decompose": []}
    orchestrator = _orchestrator(tmp_path, table=table)
    solution = orchestrator.solve(xor_task)
    assert solution is not None
    # Shares give stub_low round(9/3)=3; it used 3 of 9, leaving 6; stub_high gets min(6, 3)=3.
    assert calls == [("low", 3), ("high", 3)]
    attempt = orchestrator.attempts[-1]
    assert attempt.outcome == "evolved" and attempt.strategy == "stub_high" and attempt.generations == 2


def test_metric_only_routed_miss_escalates_to_an_admissible_strategy(tmp_path: Path, xor_task: Task) -> None:
    calls: list[str] = []

    @EVOLVE_STRATEGY.register("stub_undistillable_routed")
    def _build_undistillable(config: dict):
        def run(task, spec, runtime, *, budget, seed_comps=None) -> StrategyResult:
            calls.append("routed")
            return StrategyResult(
                strategy="routed",
                metric=0.2,
                generations_used=1,
                champion_metrics={"support_accuracy": 1.0, "query_accuracy": 1.0, "routed_undistillable": 1.0},
            )

        return run

    @EVOLVE_STRATEGY.register("stub_after_routed")
    def _build_after_routed(config: dict):
        def run(task, spec: CompTaskSpec, runtime, *, budget, seed_comps=None) -> StrategyResult:
            calls.append("composition")
            from versal.evolution.composition import minimal_composition

            comp = minimal_composition(spec.input_specs, spec.output_ref, spec.output_width, runtime.state.comp_innovations, runtime.state.rng)
            metrics = {"support_accuracy": 1.0, "support_loss": 0.0, "query_accuracy": 1.0, "query_loss": 0.0}
            champion = AssessedComposition(comp=comp, metrics=metrics, fitness=1.0, net=None)
            return StrategyResult(strategy="composition", metric=1.0, generations_used=1, champion_comp=champion, champion_metrics=metrics)

        return run

    table = {
        "evolve": ["stub_undistillable_routed", "stub_after_routed"],
        "evolve_budget": {"stub_undistillable_routed": 1.0, "stub_after_routed": 1.0},
        "budgets": {"depth0": 4},
        "decompose": [],
    }
    orchestrator = _orchestrator(tmp_path, table=table)

    solution = orchestrator.solve(xor_task)

    assert calls == ["routed", "composition"]
    assert solution is not None and solution.entry_type == "composition"
    assert orchestrator.attempts[-1].strategy == "composition"


def test_direct_strategy_solves_xor_admits_real_io_and_revisit_hits(tmp_path: Path, xor_task: Task) -> None:
    table = {"evolve": ["direct"], "accept_threshold": 0.2, "decompose": [], "budgets": {"depth0": 3}, "direct": {"pop_size": 12, "elitism": 2}}
    orchestrator = _orchestrator(tmp_path, table=table)
    first = orchestrator.solve(xor_task)
    assert first is not None
    attempt = orchestrator.attempts[-1]
    assert attempt.outcome == "evolved" and attempt.strategy == "direct"
    # The size readout rides every direct result: champion scalars plus final-population stats.
    sizes = attempt.size_metrics
    assert sizes["champion_nodes"] > 0.0 and sizes["champion_connections"] > 0.0
    assert sizes["pop_max_nodes"] >= sizes["pop_median_nodes"] > 0.0
    assert sizes["pop_max_connections"] >= sizes["pop_median_connections"]
    assert first.key is not None
    entry = orchestrator.library.load(first.key)
    assert entry.entry_type == MODULE
    assert entry.io == task_io(xor_task)  # REAL task-shaped io, not the ANY 4->2 snapshot shape
    assert entry.provenance["strategy"] == "direct"

    second = orchestrator.solve(xor_task)
    assert second is not None
    assert orchestrator.attempts[-1].outcome == "library_hit"
    assert orchestrator.counters["library_hits"] == 1


def test_direct_timeout_after_advance_retains_final_population_best(monkeypatch, tmp_path: Path, xor_task: Task, solving_genome) -> None:
    from types import SimpleNamespace

    from versal.evolution.evolver import Assessed

    config = _loop_config()
    config["orchestrator"] = {"blind_query": True}
    loop = build_loop(config)
    loop.attach_library(ModuleLibrary(tmp_path / "lib"))
    runtime = _runtime_for(loop, loop.fresh_state(random.Random(0)), threshold=0.99)
    expired = False
    runtime.deadline_exceeded = lambda: expired
    strategy = EVOLVE_STRATEGY.get("direct")(config)
    previous_best = Assessed(solving_genome.clone(), {"support_accuracy": 0.4}, 0.4, None)
    final_best_genome = solving_genome.clone()
    final_best = Assessed(final_best_genome, {"support_accuracy": 0.7}, 0.9, None)
    final_metric_best = Assessed(solving_genome.clone(), {"support_accuracy": 0.9}, 0.8, None)
    state = SimpleNamespace(population=[previous_best], topology_exhausted=False)

    def advance(_state, _adapter) -> None:
        nonlocal expired
        state.population = [final_metric_best, final_best]
        expired = True

    monkeypatch.setattr(strategy, "preflight", lambda _task, _runtime: StrategyPreflight(True, "explicit_flat"))
    monkeypatch.setattr(strategy, "_adapter", lambda _task, *, include_query=True: object())
    monkeypatch.setattr(strategy.evolver, "seed_state", lambda *_args, **_kwargs: state)
    monkeypatch.setattr(strategy.evolver, "advance", advance)

    result = strategy(xor_task, _spec(xor_task), runtime, budget=1)

    assert result.report_candidate_genome is final_best_genome
    assert result.metric == 0.7
    assert result.champion_metrics == {"support_accuracy": 0.7}
    assert result.has_report_candidate
    assert not result.has_admissible_champion


def test_direct_timeout_keeps_stronger_historical_population_best(monkeypatch, tmp_path: Path, xor_task: Task, solving_genome) -> None:
    from types import SimpleNamespace

    from versal.evolution.evolver import Assessed

    config = _loop_config()
    config["orchestrator"] = {"blind_query": True}
    loop = build_loop(config)
    loop.attach_library(ModuleLibrary(tmp_path / "lib"))
    runtime = _runtime_for(loop, loop.fresh_state(random.Random(0)), threshold=0.99)
    expired = False
    runtime.deadline_exceeded = lambda: expired
    strategy = EVOLVE_STRATEGY.get("direct")(config)
    historical_best_genome = solving_genome.clone()
    historical_best = Assessed(historical_best_genome, {"support_accuracy": 0.9}, 0.9, None)
    final_best = Assessed(solving_genome.clone(), {"support_accuracy": 0.7}, 0.7, None)
    state = SimpleNamespace(population=[historical_best], topology_exhausted=False)

    def advance(_state, _adapter) -> None:
        nonlocal expired
        state.population = [final_best]
        expired = True

    monkeypatch.setattr(strategy, "preflight", lambda _task, _runtime: StrategyPreflight(True, "explicit_flat"))
    monkeypatch.setattr(strategy, "_adapter", lambda _task, *, include_query=True: object())
    monkeypatch.setattr(strategy.evolver, "seed_state", lambda *_args, **_kwargs: state)
    monkeypatch.setattr(strategy.evolver, "advance", advance)

    result = strategy(xor_task, _spec(xor_task), runtime, budget=1)

    assert result.report_candidate_genome is historical_best_genome
    assert result.metric == 0.9
    assert result.champion_metrics == {"support_accuracy": 0.9}


def test_direct_does_not_advance_after_deadline(monkeypatch, tmp_path: Path, xor_task: Task, solving_genome) -> None:
    from types import SimpleNamespace

    from versal.evolution.evolver import Assessed

    config = _loop_config()
    config["orchestrator"] = {"blind_query": True}
    loop = build_loop(config)
    loop.attach_library(ModuleLibrary(tmp_path / "lib"))
    runtime = _runtime_for(loop, loop.fresh_state(random.Random(0)), threshold=0.95)
    runtime.deadline_exceeded = lambda: True
    strategy = EVOLVE_STRATEGY.get("direct")(config)
    best_genome = solving_genome.clone()
    population = [
        Assessed(solving_genome.clone(), {"support_accuracy": 0.2}, 0.2, None),
        Assessed(best_genome, {"support_accuracy": 0.8}, 0.8, None),
    ]
    state = SimpleNamespace(population=population, topology_exhausted=False)
    advance_calls = 0

    def advance(_state, _adapter) -> None:
        nonlocal advance_calls
        advance_calls += 1

    monkeypatch.setattr(strategy, "preflight", lambda _task, _runtime: StrategyPreflight(True, "explicit_flat"))
    monkeypatch.setattr(strategy, "_adapter", lambda _task, *, include_query=True: object())
    monkeypatch.setattr(strategy.evolver, "seed_state", lambda *_args, **_kwargs: state)
    monkeypatch.setattr(strategy.evolver, "advance", advance)

    result = strategy(xor_task, _spec(xor_task), runtime, budget=1)

    assert advance_calls == 0
    assert result.report_candidate_genome is best_genome
    assert result.metric == 0.8
    assert result.has_report_candidate
    assert not result.has_admissible_champion


def test_direct_verification_timeout_retains_support_best_for_reporting(monkeypatch, tmp_path: Path, xor_task: Task, solving_genome) -> None:
    from types import SimpleNamespace

    from versal.evolution.evolver import Assessed

    config = _loop_config()
    config["orchestrator"] = {"blind_query": True}
    loop = build_loop(config)
    loop.attach_library(ModuleLibrary(tmp_path / "lib"))
    runtime = _runtime_for(loop, loop.fresh_state(random.Random(0)), threshold=0.95)
    runtime.stall_factory = lambda _budget: lambda _generation, _best: True
    strategy = EVOLVE_STRATEGY.get("direct")(config)
    best_genome = solving_genome.clone()
    best = Assessed(best_genome, {"support_accuracy": 0.8}, 0.8, cast(SubstrateModule, object()))
    state = SimpleNamespace(population=[best], topology_exhausted=False)

    monkeypatch.setattr(strategy, "preflight", lambda _task, _runtime: StrategyPreflight(True, "explicit_flat"))
    monkeypatch.setattr(strategy, "_adapter", lambda _task, *, include_query=True: object())
    monkeypatch.setattr(strategy.evolver, "seed_state", lambda *_args, **_kwargs: state)
    monkeypatch.setattr(strategy.evolver, "evaluate_only", lambda *_args, **_kwargs: (_ for _ in ()).throw(TimeoutError))

    result = strategy(xor_task, _spec(xor_task), runtime, budget=1)

    assert result.report_candidate_genome is best_genome
    assert result.champion_genome is None
    assert result.metric == 0.8
    assert result.has_report_candidate
    assert not result.has_admissible_champion


def test_non_blind_direct_timeout_preserves_live_incumbent_champion(monkeypatch, tmp_path: Path, xor_task: Task, solving_genome) -> None:
    from types import SimpleNamespace

    from versal.evolution.evolver import Assessed

    config = _loop_config()
    loop = build_loop(config)
    loop.attach_library(ModuleLibrary(tmp_path / "lib"))
    runtime = _runtime_for(loop, loop.fresh_state(random.Random(0)), threshold=0.95)
    runtime.deadline_exceeded = lambda: True
    runtime.stall_factory = lambda _budget: lambda _generation, _best: True
    strategy = EVOLVE_STRATEGY.get("direct")(config)
    assert strategy.blind_query is False
    best_genome = solving_genome.clone()
    best = Assessed(best_genome, {"support_accuracy": 0.8}, 0.8, cast(SubstrateModule, object()))
    state = SimpleNamespace(population=[best], topology_exhausted=False)

    monkeypatch.setattr(strategy, "preflight", lambda _task, _runtime: StrategyPreflight(True, "explicit_flat"))
    monkeypatch.setattr(strategy, "_adapter", lambda _task, *, include_query=True: object())
    monkeypatch.setattr(strategy.evolver, "seed_state", lambda *_args, **_kwargs: state)

    result = strategy(xor_task, _spec(xor_task), runtime, budget=1)

    assert result.champion_genome is best_genome
    assert result.report_candidate_genome is None
    assert result.metric == 0.8
    assert result.has_admissible_champion


def test_direct_strategy_picks_temporal_adapter(temporal_task: Task, xor_task: Task) -> None:
    from versal.evolution.evolver import TaskAdapter
    from versal.temporal import TemporalTaskAdapter

    config = {
        "evolution": {"init": {"kind": "minimal"}, "mutation": {"operators": []}, "train": {"kind": "none"}},
        "fitness": {"components": []},
    }
    strategy = EVOLVE_STRATEGY.get("direct")(config)
    temporal = strategy._adapter(temporal_task)
    assert isinstance(temporal, TemporalTaskAdapter) and temporal.mode == "last"
    flat = strategy._adapter(xor_task)
    assert isinstance(flat, TaskAdapter)


def test_stamp_input_coordinates_unravels_row_major(linear_genome) -> None:
    import pytest

    from versal.evolution.init import minimal, stamp_input_coordinates

    genome = minimal(6, 1, rng=random.Random(0))
    stamped = stamp_input_coordinates(genome, (2, 3))
    coordinates = [stamped.nodes[node_id].coordinate for node_id in stamped.input_ids]
    assert coordinates == [(0.0, 0.0), (0.0, 1.0), (0.0, 2.0), (1.0, 0.0), (1.0, 1.0), (1.0, 2.0)]
    assert stamped.nodes[stamped.bias_ids[0]].coordinate is None  # only inputs carry geometry
    with pytest.raises(ValueError, match="cells"):
        stamp_input_coordinates(linear_genome, (3, 3))


def test_seed_state_seeded_front_injects_grafted_genome(tmp_path: Path, xor_task: Task, xor_adapter, solving_genome) -> None:
    from versal.evolution.registry import build_evolver
    from versal.library import ModuleLibrary, graft

    library = ModuleLibrary(tmp_path / "lib")
    key = library.add(entry_type=MODULE, payload=genome_to_dict(solving_genome), io=task_io(xor_task), provenance={})
    entry = library.load(key)

    def run_once():
        evolver = build_evolver(_loop_config())
        return evolver.seed_state(xor_adapter, random.Random(0), seeded_front=lambda tracker: [graft(entry, tracker)])

    state = run_once()
    seeded = state.population[0]
    assert len(seeded.genome.nodes) == len(solving_genome.nodes)
    assert len(seeded.genome.connections) == len(solving_genome.connections)
    assert seeded.metrics["support_accuracy"] == 1.0  # the graft flows through assess_many like everyone
    again = run_once()
    assert genome_to_dict(again.population[0].genome) == genome_to_dict(seeded.genome)  # deterministic


def test_seed_state_without_seeded_front_is_unchanged(xor_adapter) -> None:
    from versal.evolution.registry import build_evolver

    baseline = build_evolver(_loop_config()).seed_state(xor_adapter, random.Random(0))
    explicit_none = build_evolver(_loop_config()).seed_state(xor_adapter, random.Random(0), seeded_front=None)
    assert [genome_to_dict(item.genome) for item in baseline.population] == [genome_to_dict(item.genome) for item in explicit_none.population]


def test_refinement_filters_weight_only_initial_population_before_assessment(tmp_path: Path, xor_task: Task, xor_adapter, solving_genome) -> None:
    from versal.evolution.registry import build_evolver
    from versal.library import ModuleLibrary, graft
    from versal.topology import TopologyTabuSession, TopologyTabuStore

    library = ModuleLibrary(tmp_path / "lib")
    key = library.add(entry_type=MODULE, payload=genome_to_dict(solving_genome), io=task_io(xor_task), provenance={})
    entry = library.load(key)
    store = TopologyTabuStore(library.root / "topology_tabu.sqlite3")

    def run(context: str):
        evolver = build_evolver(_loop_config())
        session = TopologyTabuSession(store, context, library)
        session.prime(MODULE, entry.payload)
        evolver.topology_tabu = session
        batch_sizes: list[int] = []
        assess_many = evolver.assess_many

        def capture(genomes, adapter, state):
            batch_sizes.append(len(genomes))
            return assess_many(genomes, adapter, state)

        setattr(evolver, "assess_many", capture)
        state = evolver.seed_state(xor_adapter, random.Random(0), seeded_front=lambda tracker: [graft(entry, tracker)])
        return batch_sizes, session, evolver, state

    first_batches, first, _first_evolver, _first_state = run("same-task-lineage-config")
    assert first_batches == [2]  # warm incumbent plus one minimal architecture; six reweighted clones skipped
    first.commit()
    repeated_batches, repeated, repeated_evolver, repeated_state = run("same-task-lineage-config")
    assert repeated_batches == [1]  # the already-tested minimal architecture is skipped persistently
    assert repeated.duplicates == 7

    setattr(repeated_evolver, "crossover_op", lambda parent_a, parent_b, *, rng: parent_a.clone())
    setattr(repeated_evolver, "mutation", lambda genome, context, *, rng: genome)
    repeated_evolver.advance(repeated_state, xor_adapter)
    assert repeated_batches == [1]  # retries were rejected before another assessment batch
    assert repeated_state.topology_exhausted and repeated.exhausted


def test_direct_strategy_seed_entries_clears_bar_in_one_generation(tmp_path: Path, xor_task: Task, solving_genome) -> None:
    from versal.orchestrator import comp_task_spec

    orchestrator = _orchestrator(tmp_path, table={"evolve": ["direct", "composition"], "direct": {"pop_size": 8, "elitism": 2}})
    key = orchestrator.library.add(entry_type=MODULE, payload=genome_to_dict(solving_genome), io=task_io(xor_task), provenance={"accepted_metric": 1.0})
    entry = orchestrator.library.load(key)
    strategy = dict(orchestrator.strategies)["direct"]
    runtime = orchestrator._refine_runtime(0.99)
    result = strategy(xor_task, comp_task_spec(xor_task), runtime, budget=2, seed_entries=[entry])
    assert result.metric >= 0.99  # the grafted incumbent already clears the bar; the early exit fires
    assert result.champion_genome is not None
    # Refine fairness: the seed's own trained standing is stamped as the incumbent baseline.
    assert result.seed_metric is not None and result.seed_metric >= 0.99


def test_direct_strategy_without_seed_entries_stamps_no_seed_metric(tmp_path: Path, xor_task: Task) -> None:
    from versal.orchestrator import comp_task_spec

    orchestrator = _orchestrator(tmp_path, table={"evolve": ["direct", "composition"], "direct": {"pop_size": 4, "elitism": 1}})
    strategy = dict(orchestrator.strategies)["direct"]
    result = strategy(xor_task, comp_task_spec(xor_task), orchestrator._runtime(), budget=1)
    assert result.seed_metric is None


def test_grammar_strategy_seeds_compatible_program_into_direct(monkeypatch, tmp_path: Path, xor_task: Task, solving_genome) -> None:
    from types import SimpleNamespace

    from versal import grammar as grammar_module
    from versal.library import ModuleLibrary

    loop = build_loop(_loop_config())
    loop.attach_library(ModuleLibrary(tmp_path / "lib"))
    state = loop.fresh_state(random.Random(0))
    runtime = _runtime_for(loop, state, threshold=0.9)
    captured: list = []

    def direct(task, spec, runtime, *, budget, seed_genomes=None, **_kwargs):
        captured.extend(seed_genomes or [])
        return StrategyResult("direct", 1.0, 1, champion_genome=solving_genome, champion_metrics={"support_accuracy": 1.0})

    strategy = GrammarStrategy(direct=direct)
    strategy._grammar = SimpleNamespace(productions=[object()])
    strategy._library_keys = tuple(runtime.library.keys())
    monkeypatch.setattr(strategy, "_programs", lambda _runtime: [object()])
    monkeypatch.setattr(grammar_module, "compile_program", lambda *_args, **_kwargs: solving_genome)

    result = strategy(xor_task, _spec(xor_task), runtime, budget=4)

    assert result.strategy == "grammar" and result.generations_used == 1
    assert captured == [solving_genome]


def test_grammar_composition_timeout_retains_report_only_best(monkeypatch, tmp_path: Path, xor_task: Task) -> None:
    from types import SimpleNamespace

    from versal import grammar as grammar_module

    loop = build_loop(_loop_config())
    loop.attach_library(ModuleLibrary(tmp_path / "lib"))
    state = loop.fresh_state(random.Random(0))
    state.comp_innovations = InnovationTracker(_next_node_id=100)
    runtime = _runtime_for(loop, state, threshold=0.95)
    runtime.deadline_exceeded = lambda: True
    spec = _spec(xor_task)
    species_id = sorted(state.species_champions)[0]
    comp = _live_comp(species_id, 2, 1)
    best = AssessedComposition(comp=comp, metrics={"support_accuracy": 0.8}, fitness=0.8, net=None)
    strategy = GrammarStrategy(direct=lambda *_args, **_kwargs: StrategyResult("direct", 0.0, 0), blind_query=True)
    strategy._grammar = SimpleNamespace(productions=[object()])
    strategy._library_keys = tuple(runtime.library.keys())
    monkeypatch.setattr(strategy, "_programs", lambda _runtime: [object()])
    monkeypatch.setattr(grammar_module, "compile_program", lambda *_args, **_kwargs: comp)
    monkeypatch.setattr(loop, "run_task", lambda *_args, **_kwargs: best)

    result = strategy(xor_task, spec, runtime, budget=4)

    assert result.strategy == "grammar"
    assert result.report_candidate_comp is best
    assert result.champion_comp is None
    assert result.has_report_candidate
    assert not result.has_admissible_champion


def test_grammar_strategy_is_zero_cost_before_independent_motifs_exist(tmp_path: Path, xor_task: Task) -> None:
    from versal.library import ModuleLibrary

    loop = build_loop(_loop_config())
    loop.attach_library(ModuleLibrary(tmp_path / "empty"))
    state = loop.fresh_state(random.Random(0))
    strategy = GrammarStrategy(direct=lambda *_args, **_kwargs: StrategyResult("direct", 0.0, 0))

    result = strategy(xor_task, _spec(xor_task), _runtime_for(loop, state, threshold=0.9), budget=4)

    assert result.generations_used == 0 and result.metric == 0.0
    assert result.champion_metrics["grammar_productions"] == 0.0


def test_lookup_quick_evaluates_temporal_modules(tmp_path: Path, temporal_task: Task) -> None:
    """A direct-admitted temporal module must be reusable at lookup time through the stepped decode."""
    from tests.test_recurrence import _running_parity_genome

    orchestrator = _orchestrator(tmp_path)
    key = orchestrator.library.add(
        entry_type=MODULE,
        payload=genome_to_dict(_running_parity_genome()),
        io=task_io(temporal_task),
        provenance={"accepted_metric": 1.0, "weight_robustness": 0.5},
    )
    solution = orchestrator.solve(temporal_task)
    assert solution is not None and solution.key == key
    attempt = orchestrator.attempts[-1]
    assert attempt.outcome == "library_hit" and attempt.metric == 1.0

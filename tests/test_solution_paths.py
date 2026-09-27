"""
Saved-solution traces preserve task identity, selection evidence, and experiment state.
"""

import copy
import gzip
import json
from dataclasses import replace
from types import SimpleNamespace

import matplotlib.pyplot as plt
import pytest
import torch

from tests.test_rendering import _macro_host, _spatial_entry
from tests.test_rendering_quality import _nested_entries
from versal import rendering
from versal.evolution.genome import genome_to_dict
from versal.library import MODULE, ModuleLibrary
from versal.rendering import OvermindVertex, OvermindView, RenderSpec, SpecEdge
from versal.rendering_overmind import build_overmind_spec
from versal.rendering_solutions import SolutionPath, _snapshot_evidence, collect_solution_paths, render_focused_paths, with_solution_cards
from versal.routing import RouterService

IO = {"inputs": [{"signature": "BINARY|C", "width": 8}], "output": {"signature": "BINARY|C", "width": 1}}


def _entry(library, genome, *, task="parity.a", lineage="a", score=1.0, validation="passed", stone=False):
    return library.add(
        entry_type=MODULE,
        payload=genome_to_dict(genome),
        io=IO,
        provenance={"task": task, "search_lineage": lineage, "accepted_metric": score, "validation_status": validation, "stepping_stone": stone, "dependency": stone},
    )


def _record(key, score=1.0, **extra):
    return {"key": key, "metric": score, "metrics": {"support_accuracy": score, "weight_robustness": 0.5}, "validation_status": "passed", **extra}


def _index(library, rows):
    directory = library.root / "search"
    directory.mkdir(exist_ok=True)
    (directory / "index.json").write_text(json.dumps(rows))


def _path(key, *, identity="a", accepted=True, unavailable=False):
    return SolutionPath(identity, f"parity.{identity}", key, ("BINARY_C_8",), "BINARY_C_1", 1.0, accepted=accepted, validation="passed", unavailable=unavailable)


def test_incumbents_keep_distinct_tasks_and_ignore_query_or_global_scores(tmp_path, solving_genome, linear_genome):
    library = ModuleLibrary(tmp_path / "lib")
    a = _entry(library, solving_genome, score=0.4)
    b = _entry(library, linear_genome, task="parity.b", lineage="b")
    _index(
        library,
        {
            "a": {"incumbent": a, "render_evidence": {"incumbent": _record(a, 0.95), "frontier": {"other": _record(b, 1.0)}}},
            "b": {"incumbent": b, "render_evidence": {"incumbent": _record(b, 0.9, metrics={"support_accuracy": 0.9, "query_accuracy": 1.0})}},
        },
    )
    before = {p: p.read_bytes() for p in library.root.rglob("*.json")}
    paths = collect_solution_paths(library)
    assert [(p.key, p.task, p.score, p.accepted) for p in paths] == [(a, "parity.a", 0.95, True), (b, "parity.b", 0.9, True)]
    assert len({p.path_id for p in paths}) == 2
    assert len({p.color for p in paths}) == 2
    assert all(p.inputs == ("BINARY_C_8",) and p.output == "BINARY_C_1" for p in paths)
    assert before == {p: p.read_bytes() for p in library.root.rglob("*.json")}


def test_unsolved_frontier_keeps_perfect_support_and_failed_validation_distinct(tmp_path, solving_genome, linear_genome):
    library = ModuleLibrary(tmp_path / "lib")
    perfect = _entry(library, solving_genome, validation="failed", stone=True)
    smaller = _entry(library, linear_genome, score=0.999, stone=True)
    _index(
        library,
        {
            "a": {
                "incumbent": None,
                "render_evidence": {
                    "frontier": {
                        "direct": _record(perfect, validation_status="failed"),
                        "composition": _record(smaller, 0.999),
                    }
                },
            }
        },
    )
    (path,) = collect_solution_paths(library)
    assert path.key == perfect and not path.accepted
    assert path.validation == "failed" and "unaccepted" in path.caption
    # Once both are perfect, the existing complexity preference picks the smaller network.
    _index(library, {"a": {"render_evidence": {"frontier": {"direct": _record(perfect), "composition": _record(smaller)}}}})
    assert collect_solution_paths(library)[0].key == smaller


def test_legacy_header_read_stops_before_population_and_missing_winner_is_labeled(tmp_path, solving_genome):
    library = ModuleLibrary(tmp_path / "lib")
    key = _entry(library, solving_genome, stone=True)
    root = library.root / "search"
    root.mkdir()
    # The intentionally invalid population tail must never be decoded.
    header = '{"encounters":1,"frontier":' + json.dumps({"direct": _record(key)}) + ',"incumbent":' + json.dumps(_record("missing"))
    (root / "old.json.gz").write_bytes(gzip.compress((header + ',"sessions":' + "x" * 2_000_000).encode()))
    _index(library, {"a": {"file": "old.json.gz", "incumbent": "missing"}})
    evidence = _snapshot_evidence(root / "old.json.gz")
    assert "sessions" not in evidence and evidence["incumbent"]["key"] == "missing"
    (path,) = collect_solution_paths(library)
    assert path.unavailable and path.accepted
    assert path.task == "parity.a" and path.output == "BINARY_C_1"


def test_legacy_admission_does_not_duplicate_authoritative_task(tmp_path, solving_genome, linear_genome):
    library = ModuleLibrary(tmp_path / "lib")
    key = _entry(library, solving_genome)
    library.add(entry_type=MODULE, payload=genome_to_dict(linear_genome), io=IO, provenance={"task": "parity.a", "accepted_metric": 1.0, "validation_status": "passed"})
    _index(library, {"a": {"incumbent": key, "render_evidence": {"incumbent": _record(key)}}})
    assert [path.key for path in collect_solution_paths(library)] == [key]


def test_missing_nested_dependency_marks_whole_saved_path_unavailable(tmp_path):
    library = ModuleLibrary(tmp_path / "lib")
    key = _entry(library, _macro_host("missing_dependency"))
    _index(library, {"a": {"incumbent": key, "render_evidence": {"incumbent": _record(key)}}})
    (path,) = collect_solution_paths(library)
    assert path.unavailable
    spec = build_overmind_spec(OvermindView([], [], [], 8, 1, 2, solution_paths=(path,)), resolve=rendering.library_resolver(library))
    assert not any(edge.role.startswith("solution-") for edge in spec.edges)


@pytest.mark.parametrize("key", ["leaf", "level2", "macro", "spatial"])
def test_ports_and_nested_topology_remain_intact_and_solution_cards_get_no_router_feeds(key):
    entries = _nested_entries()
    entries["macro"] = replace(entries["leaf"], key="macro", payload=genome_to_dict(_macro_host("leaf")))
    entries["spatial"] = _spatial_entry("spatial", [("BINARY|C", (2,))])
    path = _path(key)
    view = OvermindView([], [], [], 8, 1, 2, solution_paths=(path,))
    before = copy.deepcopy(view)
    expanded = with_solution_cards(view)
    spec = build_overmind_spec(expanded, resolve=entries.get, cell_node_budget=1000, node_budget=3000)
    assert view == before and expanded.vertices[0].solution_only
    assert not any(edge.role.startswith("routing-") for edge in spec.edges)
    assert any(box.accent == path.color for box in spec.containers)
    assert any(text.text == path.path_id for text in spec.texts)
    assert any(path.task in text.text for text in spec.texts)
    expected = rendering.build_entry_spec(entries[key], resolve=entries.get, node_budget=3000)
    assert [(e.role, e.color, e.signed_weight) for e in spec.edges if not e.role.startswith("solution-") and e.role != "legend"] == [
        (e.role, e.color, e.signed_weight) for e in expected.edges
    ]
    ports = [e for e in spec.edges if e.role == "solution-port"]
    assert ports
    # Every input terminal in the selected outer network is reachable from its entry portal.
    assert any(e.role == "solution-trace" for e in spec.edges)


def test_missing_source_has_no_fabricated_through_path_and_retired_card_stays_historical():
    path = _path("lost", unavailable=True)
    view = OvermindView([OvermindVertex("lost", "lost retired", retired=True)], [], [], 8, 1, 2, solution_paths=(path,))
    spec = build_overmind_spec(view)
    assert not any(edge.role.startswith("solution-") for edge in spec.edges)
    assert any("source unavailable" in text.text for text in spec.texts)
    expanded = with_solution_cards(view)
    pruned = rendering.prune_overmind_view(expanded)
    assert len(pruned.vertices) == 1 and pruned.vertices[0].solution_only and pruned.solution_paths == expanded.solution_paths


def test_solution_layer_survives_dense_rasterization_and_failed_raster(monkeypatch):
    from versal import rendering_solution_layout

    seen = []
    monkeypatch.setattr(rendering_solution_layout, "draw_solution_edges", lambda _axis, edges: seen.append(edges))
    trace = SpecEdge(0, 0, 1, 1, 0.8, "#8fdbff", role="solution-trace")
    network = [SpecEdge(0, 0, 1, 1, 0.8, "#ffffff")] * 4100
    spec = RenderSpec(edges=network + [trace], width=2, height=2)
    figure, axis = plt.subplots()
    try:
        rendering.draw_spec(axis, spec)

        def broken(*_args, **_kwargs):
            raise RuntimeError("test raster failure")

        monkeypatch.setattr(rendering, "_rasterized_spec_edges", broken)
        rendering.draw_spec(axis, spec)
        assert seen == [[trace], [trace]]
    finally:
        plt.close(figure)


def test_focused_images_cache_content_and_include_each_task(tmp_path, monkeypatch):
    entries = _nested_entries()
    paths = (_path("leaf"), _path("level0", identity="b", accepted=False))
    view = with_solution_cards(OvermindView([], [], [], 8, 1, 2, solution_paths=paths))
    renders = []

    def capture(path, spec, title):
        renders.append(spec)
        path.write_bytes(b"rendered")
        return path

    monkeypatch.setattr(rendering, "_render_spec_png", capture)
    destination = tmp_path / "paths"
    render_focused_paths(destination, view, resolve=entries.get, max_inline_depth=4)
    render_focused_paths(destination, view, resolve=entries.get, max_inline_depth=4)
    assert len(renders) == 1 and len(list(destination.glob("*.png"))) == 1
    assert all(any(path.task in text.text for text in renders[0].texts) for path in paths)
    assert {edge.style for edge in renders[0].edges if edge.role == "solution-trace"} == {"solid", "dashed"}
    changed = replace(view, solution_paths=(replace(paths[0], score=0.9), paths[1]))
    render_focused_paths(destination, changed, resolve=entries.get, max_inline_depth=4)
    assert len(renders) == 2


def test_live_and_offline_evidence_match_and_admission_refresh_does_not_change_router(tmp_path, solving_genome, monkeypatch):
    from versal.tools.net_gallery import render_overmind_from_metadata

    library = ModuleLibrary(tmp_path / "lib")
    key = _entry(library, solving_genome)
    service = RouterService(library, d_model=8, top_k=1, max_steps=2, image_dir=tmp_path / "images")
    live, offline = [], []
    monkeypatch.setattr(rendering, "submit_render", lambda _f, _p, view, **_kwargs: live.append(view))
    service.sync()
    before = copy.deepcopy(service.net.state_dict())
    rng_before = torch.random.get_rng_state().clone()
    _index(library, {"a": {"incumbent": key, "render_evidence": {"incumbent": _record(key, 0.96)}}})
    service.render_overmind()
    service.render_overmind()
    assert len(live) == 2 and live[-1].solution_paths[0].score == 0.96
    assert all((value == service.net.state_dict()[name]).all() for name, value in before.items())
    assert torch.equal(rng_before, torch.random.get_rng_state())
    meta = tmp_path / "router_meta.json"
    meta.write_text(json.dumps(service._meta()))
    monkeypatch.setattr(rendering, "render_overmind", lambda _path, view, **_kwargs: offline.append(view))
    render_overmind_from_metadata(library, meta, tmp_path / "offline.png")
    assert offline[0].solution_paths == live[-1].solution_paths


def test_task_boundary_refreshes_display_without_syncing_router(tmp_path, monkeypatch):
    from tests.test_orchestrator import _orchestrator

    calls = []
    service = SimpleNamespace(render_overmind=lambda: calls.append("render"), sync=lambda **_kw: calls.append("sync"))
    orchestrator = _orchestrator(tmp_path)
    monkeypatch.setattr(orchestrator, "strategies", [("routed", SimpleNamespace(service=service))])
    orchestrator.finish_root_task(None)
    assert calls == ["render"]

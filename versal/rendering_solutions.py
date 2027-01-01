"""
Read-only saved-solution evidence and contract-focused portraits.

These paths describe saved executables, not the learned router's activation trace.
Population tensors, query scores, and router weights are never needed to select them.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from versal.library import INVALID_EXPANDED_COMPLEXITY, ModuleLibrary
from versal.orchestrator_types import RefinementRank, refinement_improves

if TYPE_CHECKING:
    from versal.rendering import OvermindView, ResolveFn


@dataclass(frozen=True)
class SolutionPath:
    """
    A task's saved winner or best retained attempt, independent of router membership.
    """

    identity: str
    task: str
    key: str
    inputs: tuple[str, ...]
    output: str
    score: float | None = None
    score_label: str = "support"
    accepted: bool = False
    validation: str = "not_run"
    unavailable: bool = False
    color_index: int | None = None

    @property
    def path_id(self) -> str:
        return "P" + hashlib.sha256(self.identity.encode()).hexdigest()[:6].upper()

    @property
    def color(self) -> str:
        palette = ("#8fdbff", "#f2cc60", "#a8dfbd", "#e9b8d7")
        return palette[self.color_index if self.color_index is not None else int(self.path_id[1:], 16) % len(palette)]

    @property
    def caption(self) -> str:
        status = "source unavailable" if self.unavailable else "saved winner" if self.accepted else "best attempt · unaccepted"
        score = f" · {self.score_label} {self.score:.4f}" if self.score is not None else ""
        return f"{self.path_id} · {self.task}\n{status}{score} · {self.validation}"


def contract_key(port: dict[str, Any]) -> str:
    """
    Match the existing router's displayed signature and width, without importing it.
    """
    return re.sub(r"[^0-9A-Za-z_]", "_", f"{port['signature']}:{port['width']}")


def _path_colors(paths: tuple[SolutionPath, ...]) -> tuple[SolutionPath, ...]:
    """
    Keep neighboring task winners distinguishable within the same contract pair.
    """
    used: dict[tuple[tuple[str, ...], str], set[int]] = {}
    result = []
    for path in paths:
        taken = used.setdefault((path.inputs, path.output), set())
        initial = int(path.path_id[1:], 16) % 4
        color = next(((initial + offset) % 4 for offset in range(4) if (initial + offset) % 4 not in taken), initial)
        taken.add(color)
        result.append(replace(path, color_index=color))
    return tuple(result)


@lru_cache(maxsize=256)
def _snapshot_evidence(path: Path) -> dict[str, Any]:
    """
    Read only the small sorted-JSON prefix preceding the population's sessions.

    Old snapshots can contain gigabytes of optimizer state. Bound decompression to 1 MiB;
    an unfamiliar/corrupt header falls back to library provenance, never a full load.
    """
    decoder = json.JSONDecoder()
    values: dict[str, Any] = {}
    buffer, offset = "", 0
    try:
        with gzip.open(path, "rt") as stream:
            for _ in range(64):
                chunk = stream.read(16_384)
                buffer += chunk
                while True:
                    while offset < len(buffer) and buffer[offset] in "{, \n\r\t":
                        offset += 1
                    try:
                        name, end = decoder.raw_decode(buffer, offset)
                        if name in {"sessions", "tabu"}:
                            return values
                        colon = end
                        while colon < len(buffer) and buffer[colon].isspace():
                            colon += 1
                        if colon >= len(buffer) or buffer[colon] != ":":
                            break
                        start = colon + 1
                        while start < len(buffer) and buffer[start].isspace():
                            start += 1
                        value, end = decoder.raw_decode(buffer, start)
                    except (ValueError, TypeError):
                        break
                    values[name] = value
                    offset = end
                    if "incumbent" in values and "frontier" in values:
                        return values
                if not chunk:
                    break
    except (OSError, EOFError, UnicodeError):
        pass
    return values


def collect_solution_paths(library: ModuleLibrary) -> tuple[SolutionPath, ...]:
    """
    Prefer authoritative task incumbents; rank only saved frontier records for unsolved tasks.
    """
    summaries = {row["key"]: row for row in library.summaries(include_retired=True)}
    root = library.root / "search"
    try:
        index = json.loads((root / "index.json").read_text())
    except (OSError, ValueError):
        index = {}
    groups: dict[str, list[dict[str, Any]]] = {}
    for summary in summaries.values():
        identity = summary.get("search_lineage")
        if identity:
            groups.setdefault(identity, []).append(summary)
        elif not summary.get("dependency") and not summary.get("retired"):
            # Pre-interleaving libraries still expose genuine root admissions.
            try:
                task = library.load(summary["key"]).provenance.get("task")
            except KeyError:
                continue
            if task:
                identity = "legacy:" + task + ":" + json.dumps(summary.get("io"), sort_keys=True)
                groups.setdefault(identity, []).append(summary)
    paths = []
    for identity in sorted(set(groups) | set(index)):
        saved = index.get(identity, {})
        evidence = saved.get("render_evidence")
        if evidence is None:
            filename = saved.get("file", "")
            evidence = _snapshot_evidence(root / filename) if filename and Path(filename).name == filename else {}
        members = groups.get(identity, [])
        incumbent = evidence.get("incumbent")
        incumbent_key = saved.get("incumbent") or (incumbent or {}).get("key")
        records = list((evidence.get("frontier") or {}).values())
        if incumbent_key:
            records = [incumbent or {"key": incumbent_key}]
        elif not records:
            records = [{"key": row["key"]} for row in members if not row.get("retired")]
        best, best_rank = None, None
        # Start at the highest support score, then apply the search's non-regression
        # comparator. In particular, a smaller near-perfect attempt cannot displace 1.0.
        records.sort(key=lambda row: (-float(row.get("metric", summaries.get(row["key"], {}).get("accepted_metric", -math.inf))), row["key"]))
        for record in records:
            summary = summaries.get(record["key"], {})
            metrics = record.get("metrics", {})
            metric = float(record.get("metric", summary.get("accepted_metric", -math.inf)))
            robustness = float(metrics.get("weight_robustness", summary.get("weight_robustness", 0.0)))
            try:
                complexity = library.expanded_complexity(record["key"])
            except (KeyError, ValueError, RecursionError):
                complexity = 10**18
            rank = RefinementRank(metric, robustness, complexity, str(summary.get("entry_type", "module")))
            if best_rank is None or refinement_improves(
                rank,
                best_rank,
                metric_epsilon=float(evidence.get("metric_epsilon", 0.005)),
                robustness_epsilon=float(evidence.get("robustness_epsilon", 0.01)),
            ):
                best, best_rank = record, rank
        if best is None:
            continue
        key = best["key"]
        summary = summaries.get(key, {})
        try:
            entry = library.load(key)
        except KeyError:
            entry = None
        fallback = next((row for row in members if row.get("io")), {})
        io = entry.io if entry is not None else summary.get("io", fallback.get("io", {}))
        provenance = entry.provenance if entry is not None else {}
        task = provenance.get("task")
        if not task and fallback:
            try:
                task = library.load(fallback["key"]).provenance.get("task")
            except KeyError:
                pass
        metrics = best.get("metrics", {})
        score = metrics.get("support_accuracy", best.get("metric", summary.get("accepted_metric")))
        score = float(score) if score is not None and math.isfinite(float(score)) else None
        validation = str(best.get("validation_status", summary.get("validation_status", "legacy_unverified")))
        accepted = bool(incumbent_key) or (not summary.get("dependency", True) and not provenance.get("stepping_stone") and validation in {"passed", "exhaustive"})
        paths.append(
            SolutionPath(
                identity=identity,
                task=str(task or f"unavailable task {identity[:8]}"),
                key=key,
                inputs=tuple(contract_key(port) for port in io.get("inputs", [])),
                output=contract_key(io["output"]) if io.get("output") else "",
                score=score,
                score_label="support" if "support_accuracy" in metrics else "selection",
                accepted=accepted,
                validation=validation,
                unavailable=entry is None or (best_rank is not None and best_rank.complexity >= INVALID_EXPANDED_COMPLEXITY),
            )
        )
    represented = {(path.task, path.inputs, path.output) for path in paths if not path.identity.startswith("legacy:")}
    return _path_colors(tuple(path for path in paths if not path.identity.startswith("legacy:") or (path.task, path.inputs, path.output) not in represented))


def with_solution_cards(view: OvermindView) -> OvermindView:
    """
    Add display-only cards/contracts for saved executables absent from the live router.
    """
    from versal.rendering import OvermindVertex

    vertices = list(view.vertices)
    existing = {vertex.key for vertex in vertices if not vertex.retired}
    inputs, outputs = list(view.input_signatures), list(view.output_signatures)
    for path in view.solution_paths:
        if path.key not in existing:
            vertices.append(OvermindVertex(path.key, path.key + "  saved solution only", solution_only=True))
            existing.add(path.key)
        for signature in path.inputs:
            if signature not in inputs:
                inputs.append(signature)
        if path.output and path.output not in outputs:
            outputs.append(path.output)
    return replace(view, vertices=vertices, input_signatures=inputs, output_signatures=outputs, solution_paths=_path_colors(view.solution_paths))


def render_focused_paths(out_dir: Path, view: OvermindView, *, resolve: ResolveFn | None, max_inline_depth: int) -> None:
    """
    Refresh only changed contract portraits; the manifest is derived image-cache state.
    """
    from versal.rendering import _render_spec_png
    from versal.rendering_overmind import build_overmind_spec

    groups: dict[tuple[tuple[str, ...], str], list[SolutionPath]] = {}
    for path in view.solution_paths:
        groups.setdefault((path.inputs, path.output), []).append(path)
    if not groups:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "index.json"
    try:
        previous = json.loads(manifest_path.read_text())
    except (OSError, ValueError):
        previous = {}
    manifest = {}
    for (inputs, output), paths in sorted(groups.items()):
        pair_hash = hashlib.sha256(json.dumps([inputs, output]).encode()).hexdigest()[:8]
        stem = "__".join([*(inputs or ("unknown_input",)), output or "unknown_output"])
        filename = f"{stem[:160]}__{pair_hash}.png"
        selected = {path.key for path in paths}
        # A small local context retains real routing neighbors without redrawing every expert.
        neighbor_indices = set()
        for source, target, _weight in view.pathways:
            if view.vertices[source].key in selected or view.vertices[target].key in selected:
                neighbor_indices.update((source, target))
        kept = [i for i, vertex in enumerate(view.vertices) if vertex.key in selected and not vertex.retired]
        kept.extend(i for i in sorted(neighbor_indices) if i not in kept and not view.vertices[i].retired and len(kept) < len(selected) + 4)
        mapping = {old: new for new, old in enumerate(kept)}
        focused = replace(
            view,
            vertices=[view.vertices[i] for i in kept],
            input_signatures=list(inputs),
            output_signatures=[output] if output else [],
            pathways=[(mapping[s], mapping[t], w) for s, t, w in view.pathways if s in mapping and t in mapping],
            solution_paths=tuple(paths),
        )
        spec = build_overmind_spec(
            focused, resolve=resolve, columns=2, cell_node_budget=600, node_budget=3000, legend_mode="adaptive", max_inline_depth=max_inline_depth, focus=True
        )
        digest = hashlib.sha256(json.dumps(asdict(spec), sort_keys=True).encode()).hexdigest()
        manifest[filename] = {"sha256": digest, "paths": [asdict(path) for path in paths]}
        if previous.get(filename, {}).get("sha256") == digest and (out_dir / filename).exists():
            continue
        _render_spec_png(out_dir / filename, spec, f"saved solutions · {' + '.join(inputs)} → {output}")
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(manifest_path)

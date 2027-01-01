"""Deterministic, read-only run-summary reporting.

The reporter deliberately consumes only the durable run ledger, run-pinned config and task-pool
artifacts, and optional small library metadata. It never opens task checkpoints or entry payloads,
so it is safe to run against a live, crashed, resumed, or historical experiment directory.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from versal.quality_reporting import quality_evidence
from versal.utils.files import file_sha256

REPORT_SCHEMA_VERSION = 3
RUNG_FIELDS = (
    "rung",
    "task_count",
    "quality_metric",
    "quality_defined_count",
    "quality_evaluated_count",
    "quality_mean",
    "quality_max",
    "baseline_mean",
    "quality_gain_mean",
    "support_label_coverage",
    "validation_statuses",
    "query_count",
    "query_coverage",
    "highest_held_out_accuracy",
    "mean_held_out_accuracy",
    "winning_task",
    "support_maximum",
    "support_mean",
    "accepted_outcomes",
    "full_contract_acceptances",
    "scoped_acceptances",
    "failures",
    "admissions",
    "seconds",
    "summary",
)
ACCEPTED_OUTCOMES = frozenset(("evolved", "library_hit", "refined", "decomposed"))


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _tasks(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Read known ledgers while remaining forward-compatible with additive wrapper schemas."""

    for key in ("tasks", "task_records", "records"):
        value = summary.get(key)
        if isinstance(value, list):
            return [row for row in value if isinstance(row, dict)]
    report = summary.get("report")
    if isinstance(report, dict):
        return _tasks(report)
    return []


def _held_out(row: dict[str, Any]) -> float | None:
    # New ledgers carry the literal sample-level rail explicitly; report_metric remains the
    # configurable legacy score (which may be task-exact rather than accuracy).
    if "query_accuracy" in row:
        return _finite(row.get("query_accuracy")) if row.get("query_status") == "evaluated" else None
    direct = _finite(row.get("report_metric"))
    if direct is not None:
        return direct
    task_metrics = row.get("task_metrics")
    if isinstance(task_metrics, dict):
        for key in ("query_accuracy", "query_covered_accuracy", "query_task_exact"):
            value = _finite(task_metrics.get(key))
            if value is not None:
                return value
    metrics = row.get("report_metrics")
    if isinstance(metrics, dict):
        for key in ("query_accuracy", "accuracy", "query_task_exact"):
            value = _finite(metrics.get(key))
            if value is not None:
                return value
    return None


def _support(row: dict[str, Any]) -> float | None:
    if "support_accuracy" in row:
        return _finite(row.get("support_accuracy")) if row.get("support_status") == "evaluated" else None
    value = _finite(row.get("metric"))
    if value is not None:
        return value
    metrics = row.get("champion_metrics")
    if isinstance(metrics, dict):
        for key in ("support_accuracy", "accuracy"):
            value = _finite(metrics.get(key))
            if value is not None:
                return value
    return None


def _row_quality(row: dict[str, Any], split: str) -> dict[str, Any]:
    evidence = (row.get("quality") or {}).get(split)
    return evidence if evidence else quality_evidence(row.get("task_metrics") or {}, split)


def _quality_groups(rows: list[dict[str, Any]], split: str = "query") -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        item = _row_quality(row, split)
        grouped[f"{item['name']}@{item.get('policy_version') or 'legacy'}"].append(item)
    result = {}
    for key, items in sorted(grouped.items()):
        known = items[0]["name"] != "unspecified_contract_quality"
        values = [item["value"] for item in items if item["defined"] and item["value"] is not None]
        baselines = [item["baseline"] for item in items if item["baseline"] is not None]
        gains = [item["gain_over_baseline"] for item in items if item["gain_over_baseline"] is not None]
        result[key] = {
            "metric": items[0]["name"],
            "policy_version": items[0].get("policy_version"),
            "task_count": len(items),
            "evaluated_count": sum(item["value"] is not None for item in items),
            "defined_count": len(values),
            "mean": _mean(values) if known else None,
            "max": max(values) if values and known else None,
            "baseline_mean": _mean(baselines) if known else None,
            "gain_mean": _mean(gains) if known else None,
            "definition_statuses": dict(Counter(item["status"] for item in items)),
        }
    return result


def _quality_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups = _quality_groups(rows)
    comparable = next(iter(groups.values())) if len(groups) == 1 else {}
    return {
        "quality_metric": comparable.get("metric", "mixed" if groups else "unavailable"),
        "quality_defined_count": sum(group["defined_count"] for group in groups.values()),
        "quality_evaluated_count": sum(group["evaluated_count"] for group in groups.values()),
        "quality_mean": comparable.get("mean"),
        "quality_max": comparable.get("max"),
        "baseline_mean": comparable.get("baseline_mean"),
        "quality_gain_mean": comparable.get("gain_mean"),
        "support_label_coverage": ", ".join(
            sorted(
                {
                    f"{int(item['observed_classes'])}/{int(item['declared_classes'])}"
                    for row in rows
                    if (item := _row_quality(row, "support")).get("observed_classes") is not None and item.get("declared_classes") is not None
                }
            )
        ),
        "validation_statuses": dict(Counter(row.get("validation_status", "not_run") for row in rows)),
    }


def _mean(values: Iterable[float]) -> float | None:
    materialized = list(values)
    return sum(materialized) / len(materialized) if materialized else None


def _first_occurrences(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return independent task identities once, deriving repeat status for legacy ledgers."""

    seen: set[tuple[Any, Any]] = set()
    output: list[dict[str, Any]] = []
    for row in tasks:
        identity = (row.get("rung"), row.get("task"))
        repeated = bool(row.get("is_repeat")) if "is_repeat" in row else identity in seen
        if not repeated:
            output.append(row)
        seen.add(identity)
    return output


def _validation_events(row: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Keep candidate validation separate from other validation performed in the task.
    """
    events = []
    for strategy, evidence in (row.get("strategy_evidence") or {}).items():
        recorded = evidence.get("validation_events")
        if recorded is None:
            recorded = [evidence["last_validation"]] if evidence.get("last_validation") else []
        events.extend({"strategy": strategy, **event} for event in recorded)
    if not events and row.get("validation_status", "not_run") not in {"not_run", "disabled"}:
        events.append({key: row.get(key) for key in ("candidate_id", "strategy", "validation_status", "validation_metrics")})
    return events


def _sentence(rung: int, rows: list[dict[str, Any]], failures: int) -> str:
    groups = _quality_groups(rows)
    parts = []
    for name, group in groups.items():
        if group["mean"] is not None:
            parts.append(
                f"{name}: {group['defined_count']}/{group['task_count']} defined, mean {group['mean']:.4f}, best {group['max']:.4f}, baseline {_display(group['baseline_mean'])}"
            )
        else:
            parts.append(f"{name}: no defined, comparable held-out quality")
    return f"Rung {rung}: {'; '.join(parts) or 'no evaluated tasks'}; {failures} failed attempt(s)."


def _rung_rows(tasks: list[dict[str, Any]], configured_rungs: Iterable[Any]) -> list[dict[str, Any]]:
    by_rung: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in tasks:
        raw_rung = row.get("rung")
        if raw_rung is None:
            continue
        try:
            rung = int(raw_rung)
        except (TypeError, ValueError):
            continue
        by_rung[rung].append(row)
    rung_numbers = {int(rung) for rung in configured_rungs if str(rung).lstrip("-").isdigit()}
    rung_numbers.update(by_rung)
    output: list[dict[str, Any]] = []
    for rung in sorted(rung_numbers):
        rows = by_rung.get(rung, [])
        held = [(value, str(row.get("task", ""))) for row in rows if (value := _held_out(row)) is not None]
        support = [value for row in rows if (value := _support(row)) is not None]
        highest = max((item[0] for item in held), default=None)
        winner = min((task for value, task in held if value == highest), default="") if highest is not None else ""
        failures = sum(str(row.get("outcome", "")) == "failed" for row in rows)
        query_values = [value for value, _task in held]
        output.append(
            {
                "rung": rung,
                **_quality_summary(rows),
                "task_count": len(rows),
                "query_count": len(held),
                "query_coverage": len(held) / len(rows) if rows else None,
                "highest_held_out_accuracy": highest,
                "mean_held_out_accuracy": _mean(query_values),
                "winning_task": winner or None,
                "support_maximum": max(support) if support else None,
                "support_mean": _mean(support),
                "accepted_outcomes": sum(str(row.get("outcome", "")) in ACCEPTED_OUTCOMES for row in rows),
                "failures": failures,
                "admissions": sum(len(row.get("new_library_keys", [])) for row in rows if isinstance(row.get("new_library_keys", []), list)),
                "seconds": sum(_finite(row.get("seconds")) or 0.0 for row in rows),
                "summary": _sentence(rung, rows, failures),
                "full_contract_acceptances": sum(row.get("outcome") in ACCEPTED_OUTCOMES and row.get("acceptance_scope", "full_contract") == "full_contract" for row in rows),
                "scoped_acceptances": sum(row.get("outcome") in ACCEPTED_OUTCOMES and row.get("acceptance_scope") == "observed_labels" for row in rows),
            }
        )
    return output


def _read_optional_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text()) if path.is_file() else None
    except (OSError, ValueError):
        return None


def _routed_exercised(row: dict[str, Any]) -> bool:
    work = row.get("strategy_work")
    if work:
        return (work.get("routed") or {}).get("evaluations", 0) > 0
    evidence = (row.get("strategy_evidence") or {}).get("routed") or {}
    latest = (evidence.get("latest") or {}).get("strategy_metrics") or {}
    return bool(evidence.get("distillation_events")) or "router_score" in latest or "router_score" in (row.get("strategy_metrics") or {})


def build_run_report(run_dir: Path, library: Path | None = None) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    summary_path = run_dir / "run_summary.json"
    summary = json.loads(summary_path.read_text())
    if not isinstance(summary, dict):
        raise ValueError("run_summary.json must contain a JSON object")
    tasks = _tasks(summary)
    first_occurrences = _first_occurrences(tasks)
    held = [value for row in tasks if (value := _held_out(row)) is not None]
    support = [value for row in tasks if (value := _support(row)) is not None]
    first_held = [value for row in first_occurrences if (value := _held_out(row)) is not None]
    first_support = [value for row in first_occurrences if (value := _support(row)) is not None]
    outcome_counts = Counter(str(row.get("outcome", "unknown")) for row in tasks)
    strategy_counts = Counter(str(row.get("strategy")) for row in tasks if row.get("strategy") is not None)
    representation_counts = Counter(
        str(row.get("representation") or ("field" if row.get("strategy") == "field" else ("composition" if row.get("strategy") == "composition" else "flat")))
        for row in tasks
        if row.get("strategy") is not None
    )
    report_strategy_counts = Counter(str(row.get("report_strategy") or "legacy_unattributed") for row in tasks if _held_out(row) is not None)
    report_representation_counts = Counter(
        str(row.get("report_representation") or (row.get("report_strategy") if row.get("report_strategy") is not None else "legacy_unattributed"))
        for row in tasks
        if _held_out(row) is not None
    )
    stage_seconds: Counter[str] = Counter()
    lifecycle_seconds: Counter[str] = Counter()
    strategy_work: dict[str, Counter[str]] = defaultdict(Counter)
    resource_events: Counter[str] = Counter()
    strategy_metrics: dict[str, list[float]] = defaultdict(list)
    for row in tasks:
        lifecycle_seconds.update(row.get("lifecycle_seconds") or {})
        for name, work in (row.get("strategy_work") or {}).items():
            strategy_work[name].update(work)
        if isinstance(row.get("stage_seconds"), dict):
            for name, value in row["stage_seconds"].items():
                if (number := _finite(value)) is not None:
                    stage_seconds[str(name)] += number
        if isinstance(row.get("resource_metrics"), dict):
            for name, value in row["resource_metrics"].items():
                if (number := _finite(value)) is not None and number:
                    resource_events[str(name)] += 1
        if isinstance(row.get("strategy_metrics"), dict):
            for name, value in row["strategy_metrics"].items():
                if (number := _finite(value)) is not None:
                    strategy_metrics[str(name)].append(number)
    gaps = [support_value - query for row in tasks if (support_value := _support(row)) is not None and (query := _held_out(row)) is not None]
    first_gaps = [support_value - query for row in first_occurrences if (support_value := _support(row)) is not None and (query := _held_out(row)) is not None]

    provenance_files: list[dict[str, Any]] = []
    for name in ("run_summary.json", "run_manifest.json", "config.toml", "config.effective.json", "task_pool.json"):
        path = run_dir / name
        if path.is_file():
            provenance_files.append({"path": name, "sha256": file_sha256(path), "size": path.stat().st_size})
    library_metadata: dict[str, Any] | None = None
    if library is not None:
        index_path = library.resolve() / "index.json"
        motifs_path = library.resolve() / "motifs.json"
        index = _read_optional_json(index_path)
        motifs = _read_optional_json(motifs_path)
        library_metadata = {
            "path": str(library.resolve()),
            "index_entries": len(index) if isinstance(index, list) else None,
            "index_sha256": file_sha256(index_path) if index_path.is_file() else None,
            "motifs_sha256": file_sha256(motifs_path) if motifs_path.is_file() else None,
            "motif_count": len(motifs.get("motifs", [])) if isinstance(motifs, dict) and isinstance(motifs.get("motifs"), list) else None,
            "field_entries": sum(row.get("representation") == "field" for row in index) if isinstance(index, list) else None,
            "field_exclusions": ["flat_grafting", "flat_macros", "live_flat_module_pool", "grammar_induction", "motif_claims"],
        }

    start_manifest = _read_optional_json(run_dir / "run_manifest.json")
    start_size = 0
    manifest_library = start_manifest.get("library_start") if isinstance(start_manifest, dict) else None
    if isinstance(manifest_library, dict) and manifest_library.get("entry_count") is not None:
        start_size = int(manifest_library["entry_count"])
    end_size = int(summary.get("library_size", 0) or 0)
    if not isinstance(manifest_library, dict) or manifest_library.get("entry_count") is None:
        # Legacy inference: exact count only. New runs use the immutable content identity above.
        if tasks:
            first_size = int(tasks[0].get("library_size", 0) or 0)
            first_admissions = len(tasks[0].get("new_library_keys", [])) if isinstance(tasks[0].get("new_library_keys", []), list) else 0
            start_size = max(0, first_size - first_admissions)
    task_pool = summary.get("task_pool") if isinstance(summary.get("task_pool"), dict) else {}
    tasks_to_run = int(summary.get("tasks_to_run", len(tasks)) or 0)
    unique_pool_references = int(task_pool.get("unique_references", task_pool.get("entries", 0)) or 0)
    revisit_slots = int(task_pool.get("revisit_slots", max(0, tasks_to_run - unique_pool_references)) or 0)
    repeated_attempts = len(tasks) - len(first_occurrences)
    counters = summary.get("counters") if isinstance(summary.get("counters"), dict) else {}
    routed_rows = [row for row in tasks if _routed_exercised(row)]
    distillations = []
    for row in routed_rows:
        evidence = (row.get("strategy_evidence") or {}).get("routed", {})
        events = evidence.get("distillation_events")
        if events is None:
            legacy = evidence.get("last_validation") or evidence.get("latest") or row
            metrics = legacy.get("strategy_metrics", {})
            events = [metrics] if "distilled_score" in metrics else []
        distillations.extend(events)
    distillation_gaps = [value for event in distillations if (value := _finite(event.get("distillation_gap"))) is not None]
    distilled = sum(bool(event.get("distillation_succeeded", event.get("distilled_score", -math.inf) >= summary.get("accept_threshold", 0.95))) for event in distillations)
    validation_events = [event for row in tasks for event in _validation_events(row)]
    compilation: Counter[str] = Counter()
    for row in tasks:
        compilation.update(((row.get("strategy_evidence") or {}).get("grammar") or {}).get("compilation", {}))
    pending = int(summary.get("tasks_pending", bool(summary.get("pending_task"))))
    completed = int(
        summary.get("tasks_completed", sum(row.get("completion_status") != "pending" for row in tasks) - (pending if not any("completion_status" in row for row in tasks) else 0))
    )
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "source_schema_version": summary.get("schema_version"),
        "provenance": {
            "run_dir": str(run_dir),
            "files": provenance_files,
            "library": library_metadata,
            "dataset": summary.get("dataset_provenance"),
            "task_pool": task_pool,
            "start_manifest": start_manifest,
        },
        "run": {
            "status": summary.get("status", "unknown"),
            "seed": summary.get("seed"),
            "tasks_attempted": int(summary.get("tasks_attempted", len(tasks)) or 0),
            "tasks_completed": completed,
            "tasks_pending": pending,
            "query_evaluated": len(held),
            "tasks_to_run": tasks_to_run,
            "unique_tasks_attempted": len(first_occurrences),
            "repeated_attempts": repeated_attempts,
            "unique_pool_references": unique_pool_references,
            "revisit_slots": revisit_slots,
            "generations": sum(int(work.get("generations", 0)) for work in strategy_work.values()) if strategy_work else int(summary.get("generations_run", 0)),
            "shared_rounds": sum(int(row.get("generations", 0)) for row in tasks if row.get("strategy_work")),
            "preparation_steps": sum(int(work.get("preparation_steps", 0)) for work in strategy_work.values()),
            "composition_generations": summary.get("composition_generations", summary.get("generations_run")),
            "seconds": sum(_finite(row.get("seconds")) or 0.0 for row in tasks),
            "search_metric": summary.get("search_metric", "metric"),
            "report_metric": summary.get("report_metric", "report_metric"),
        },
        "quality": {
            "query_metric_groups": _quality_groups(tasks),
            "support_metric_groups": _quality_groups(tasks, "support"),
            "query_definition_statuses": dict(Counter(_row_quality(row, "query")["status"] for row in tasks)),
            "query_defined_count": sum(_row_quality(row, "query")["defined"] for row in tasks),
            "validation_statuses": dict(Counter(row.get("validation_status", "not_run") for row in tasks)),
            "task_validation_event_statuses": dict(Counter(event.get("validation_status", "not_run") for event in validation_events)),
            "tasks_with_validation": sum(bool(_validation_events(row)) for row in tasks),
            "full_contract_acceptances": sum(row.get("outcome") in ACCEPTED_OUTCOMES and row.get("acceptance_scope", "full_contract") == "full_contract" for row in tasks),
            "scoped_acceptances": sum(row.get("outcome") in ACCEPTED_OUTCOMES and row.get("acceptance_scope") == "observed_labels" for row in tasks),
            "held_out_query_count": len(held),
            "held_out_query_coverage": len(held) / len(tasks) if tasks else None,
            "held_out_accuracy_mean": _mean(held),
            "held_out_accuracy_max": max(held) if held else None,
            "support_count": len(support),
            "support_accuracy_mean": _mean(support),
            "support_accuracy_max": max(support) if support else None,
            "support_query_gap_mean": _mean(gaps),
            "first_occurrence": {
                "task_count": len(first_occurrences),
                "held_out_query_count": len(first_held),
                "held_out_accuracy_mean": _mean(first_held),
                "held_out_accuracy_max": max(first_held) if first_held else None,
                "support_count": len(first_support),
                "support_accuracy_mean": _mean(first_support),
                "support_accuracy_max": max(first_support) if first_support else None,
                "support_query_gap_mean": _mean(first_gaps),
            },
        },
        "outcomes": dict(sorted(outcome_counts.items())),
        "strategies": {
            # Compatibility aliases retain the pre-attribution report surface; both mean selected.
            "task_usage": dict(sorted(strategy_counts.items())),
            "representations": dict(sorted(representation_counts.items())),
            "selected_task_usage": dict(sorted(strategy_counts.items())),
            "selected_representations": dict(sorted(representation_counts.items())),
            "held_out_task_usage": dict(sorted(report_strategy_counts.items())),
            "held_out_representations": dict(sorted(report_representation_counts.items())),
            "stage_seconds": dict(sorted(stage_seconds.items())),
            "work": {name: dict(work) for name, work in sorted(strategy_work.items())},
            "metrics": {name: {"count": len(values), "mean": _mean(values), "max": max(values)} for name, values in sorted(strategy_metrics.items())},
        },
        "behavior": {
            "decomposition_count": sum(bool(row.get("decompose_op")) for row in tasks),
            "refinement_count": int(outcome_counts.get("refined", 0)),
            "library_hit_count": int(outcome_counts.get("library_hit", 0)),
            "deadline_count": sum(row.get("failure_stage") == "time_budget" for row in tasks),
            "cross_resolution_reuse_count": sum(float((row.get("task_metrics") or {}).get("cross_resolution_reuse", 0.0)) > 0 for row in tasks),
            "routed_attempt_count": len(routed_rows),
            "routed_distilled_count": distilled,
            "routed_distillation_attempts": len(distillations),
            "grammar_compilation": dict(compilation),
            "routed_undistillable_count": len(distillations) - distilled,
            "routed_distillation_gap_mean": _mean(distillation_gaps),
        },
        "resources": {
            "lifecycle_seconds": dict(sorted(lifecycle_seconds.items())),
            "events": dict(sorted(resource_events.items())),
            "counters": counters,
            "dataset": {
                "pool_load_seconds": _finite((summary.get("task_pool") or {}).get("load_seconds")) if isinstance(summary.get("task_pool"), dict) else None,
                "task_load_seconds": sum(_finite(row.get("task_load_seconds")) or 0.0 for row in tasks),
            },
        },
        "storage": {
            "library_start_entries": start_size,
            "library_peak_entries": max((int(row.get("library_size", 0) or 0) for row in tasks), default=end_size),
            "library_end_entries": end_size,
            "admissions": sum(len(row.get("new_library_keys", [])) for row in tasks if isinstance(row.get("new_library_keys", []), list)),
            "gc_removed": int(summary.get("gc_removed", 0) or 0),
        },
        "task_evidence": [
            {
                "task": row.get("task"),
                "rung": row.get("rung"),
                "quality": {split: _row_quality(row, split) for split in ("support", "query")},
                "validation_status": row.get("validation_status", "not_run"),
                "validation_metrics": row.get("validation_metrics", {}),
                "strategies": row.get("strategy_evidence", {}),
                "validation_events": _validation_events(row),
                **{
                    key: row.get(key)
                    for key in ("acceptance_scope", "observed_labels", "acceptance_reason", "termination_reason", "executable_status", "distillation_status", "completion_status")
                },
            }
            for row in tasks
        ],
        "rungs": _rung_rows(tasks, summary.get("rungs", [])),
        "limitations": [
            "Contract quality is aggregated only within a known metric family and policy version. Literal accuracy fields are secondary diagnostics.",
            "Lifecycle timers are exclusive; historical stage timers may include nested work and must not be added to lifecycle totals.",
            "Missing held-out values are excluded from aggregates and rendered as N/A; valid zeroes are retained.",
            "The report is observational and cannot establish causality or matched-baseline superiority.",
            "Live end-state library metadata is index-level; the immutable starting identity hashes payload files without decoding them.",
            "Attempt-weighted aggregates include configured revisits; first-occurrence aggregates count each rung/task identity once.",
        ],
    }


def _display(value: Any, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _csv_text(rows: list[dict[str, Any]]) -> str:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=RUNG_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: _display(row.get(key)) if key not in ("summary", "winning_task") else (row.get(key) or "N/A") for key in RUNG_FIELDS})
    return output.getvalue()


def _markdown(report: dict[str, Any]) -> str:
    run, quality = report["run"], report["quality"]
    lines = [
        "# Run report",
        "",
        "## Provenance",
        "",
        (
            f"This report was derived from `{report['provenance']['run_dir']}` using report schema {report['schema_version']}. "
            "It reads only the durable summary, pinned configs and task manifest, and optional library metadata."
        ),
        "",
    ]
    lines.extend(f"- `{item['path']}`: `{item['sha256']}` ({item['size']:,} bytes)" for item in report["provenance"]["files"])
    dataset = report["provenance"].get("dataset")
    if isinstance(dataset, dict):
        revision = dataset.get("revision") or "local"
        selection = dataset.get("selection_algorithm") or "unspecified"
        lines.append(f"- Dataset `{dataset.get('source', 'unknown')}` at revision `{revision}`; selection `{selection}`.")
    start_manifest = report["provenance"].get("start_manifest")
    if isinstance(start_manifest, dict):
        code = start_manifest.get("code") or {}
        library_start = start_manifest.get("library_start") or {}
        dirty = code.get("git_dirty")
        dirty_label = "unknown worktree state" if dirty is None else ("dirty worktree" if dirty else "clean worktree")
        lines.append(f"- Code commit `{code.get('git_commit') or 'unavailable'}`; {dirty_label}.")
        if library_start.get("entry_count") is not None:
            lines.append(f"- Starting library: {int(library_start['entry_count'])} entries; content hash `{library_start.get('content_sha256', 'unavailable')}`.")
        elif library_start.get("reason"):
            lines.append(f"- Starting library identity unavailable: {library_start['reason']}.")
    lines.extend(
        [
            "",
            "## Run and contract quality",
            "",
            f"Status `{run['status']}`; {run['tasks_attempted']}/{run['tasks_to_run']} attempts; {run['shared_rounds']} shared rounds; "
            f"{run['generations']} completed strategy generations; {run['preparation_steps']} preparation steps. "
            f"Recorded task time: {_display(run['seconds'], 1)} seconds. "
            f"Completed attempts: {run['tasks_completed']}; pending: {run['tasks_pending']}.",
            f"Held-out queries evaluated: {quality['held_out_query_count']}; defined contract quality: {quality['query_defined_count']}. "
            "Different quality families are reported separately.",
            "",
            "| Metric and policy | Evaluated | Defined | Mean quality | Best quality | Baseline mean | Mean gain |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, group in quality["query_metric_groups"].items():
        cells = [name, group["evaluated_count"], group["defined_count"], *[_display(group[key]) for key in ("mean", "max", "baseline_mean", "gain_mean")]]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    lines.extend(
        [
            "",
            f"Definition status: {quality['query_definition_statuses']}.",
            f"Selected candidate validation: {quality['validation_statuses']}. Other candidates remain separately attributed in task evidence.",
            f"Validation events across tasks: {quality['task_validation_event_statuses']}.",
            f"Full-contract acceptances: {quality['full_contract_acceptances']}; observed-label scoped acceptances: {quality['scoped_acceptances']}.",
            "",
            "## Per-rung results",
            "",
            "| Rung | Tasks | Metric | Defined quality | Best quality | Mean quality | Raw accuracy mean | Full / Scoped accepted | Support labels | Failed | Seconds |",
            "|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---:|",
        ]
    )
    for row in report["rungs"]:
        cells = [
            row["rung"],
            row["task_count"],
            row["quality_metric"],
            row["quality_defined_count"],
            _display(row["quality_max"]),
            _display(row["quality_mean"]),
            _display(row["mean_held_out_accuracy"]),
            f"{row['full_contract_acceptances']} / {row['scoped_acceptances']}",
            row["support_label_coverage"] or "N/A",
            row["failures"],
            _display(row["seconds"], 1),
        ]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    lines.extend(["", "### One-sentence rung summaries", ""])
    lines.extend(f"- {row['summary']}" for row in report["rungs"])
    lines.extend(
        [
            "",
            "## Raw accuracy diagnostics",
            "",
            (
                f"Across tasks with both measurements, mean support minus held-out query accuracy was {_display(quality['support_query_gap_mean'])}. "
                "These literal accuracy diagnostics are secondary to contract quality and do not establish generalization."
            ),
            "",
            "## Strategy usage",
            "",
            "Selected/admission paths:",
            "",
        ]
    )
    lines.extend(f"- `{name}`: {count} task record(s)" for name, count in report["strategies"]["selected_task_usage"].items())
    lines.extend(["", "Held-out evaluated paths:", ""])
    lines.extend(f"- `{name}`: {count} held-out evaluation(s)" for name, count in report["strategies"]["held_out_task_usage"].items())
    behavior = report["behavior"]
    lines.extend(
        [
            "",
            "## Decomposition, refinement, and library behavior",
            "",
            (
                f"The ledger records {behavior['decomposition_count']} decomposition-marked task(s), {behavior['refinement_count']} refinement outcome(s), "
                f"and {behavior['library_hit_count']} library-hit outcome(s). Library size moved from {report['storage']['library_start_entries']} to "
                f"{report['storage']['library_end_entries']} entries, peaked at {report['storage']['library_peak_entries']}, admitted "
                f"{report['storage']['admissions']} entries, and removed {report['storage']['gc_removed']} during GC."
            ),
            (
                f"Routing was exercised on {behavior['routed_attempt_count']} task(s): {behavior['routed_distilled_count']} distilled result(s), "
                f"{behavior['routed_undistillable_count']} undistillable result(s), and mean recorded distillation gap "
                f"{_display(behavior['routed_distillation_gap_mean'])}."
            ),
            "",
            "## Timing and resource events",
            "",
            f"Recorded task time totals {_display(run['seconds'], 1)} seconds, including {behavior['deadline_count']} deadline-marked task(s).",
            "",
        ]
    )
    lifecycle = report["resources"]["lifecycle_seconds"]
    lines.append("Exclusive lifecycle timings:" if lifecycle else "Historical stage timings (may overlap):")
    lines.extend(f"- `{name}`: {_display(seconds, 1)} seconds" for name, seconds in (lifecycle or report["strategies"]["stage_seconds"]).items())
    lines.extend(["", "Completed strategy work:", ""])
    for name, work in report["strategies"]["work"].items():
        lines.append(
            f"- `{name}`: {int(work.get('generations', 0))} generations; {int(work.get('preparation_steps', 0))} preparation steps; "
            f"{int(work.get('evaluations', 0))} evaluations; {_display(work.get('seconds'), 1)} seconds."
        )
    dataset_timing = report["resources"].get("dataset", {})
    if dataset_timing.get("pool_load_seconds") is not None:
        lines.append(f"- `task_pool_discovery`: {_display(dataset_timing['pool_load_seconds'], 1)} seconds")
    if dataset_timing.get("task_load_seconds"):
        lines.append(f"- `task_materialization`: {_display(dataset_timing['task_load_seconds'], 1)} seconds")
    if report["resources"]["events"]:
        lines.extend(["", "Resource metric events:", ""])
        lines.extend(f"- `{name}`: {count}" for name, count in report["resources"]["events"].items())
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {item}" for item in report["limitations"])
    return "\n".join(lines) + "\n"


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def write_run_report(run_dir: Path | str, library: Path | str | None = None) -> dict[str, Any]:
    directory = Path(run_dir)
    report = build_run_report(directory, Path(library) if library is not None else None)
    _atomic_write(directory / "rung_summary.csv", _csv_text(report["rungs"]).encode())
    _atomic_write(directory / "run_report.json", (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    _atomic_write(directory / "run_report.md", _markdown(report).encode())
    return report

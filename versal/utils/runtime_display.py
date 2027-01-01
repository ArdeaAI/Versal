"""
Human-facing Rich output for orchestrated runs.

JSON remains the exhaustive diagnostic record. This module renders the smaller operational story:
the current activity, completed task results, and the two literal accuracy rails. Individual stage
history is available through verbose output.
"""

from collections import Counter
from typing import Any

from rich.console import Console, Group
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

from versal.quality_reporting import quality_evidence
from versal.utils.status import BOARD, activity_text

STAGES: dict[str, tuple[str, str]] = {
    "load_task": ("Load task", "stream the selected Parquet row into the one-task resident slot"),
    "lookup": ("Reuse", "test compatible learned solutions"),
    "refine": ("Refine", "improve a retrieved solution without regression"),
    "routed": ("Route experts", "combine frozen experts and distill an executable pathway"),
    "grammar": ("Apply grammar", "synthesize from independently recurring structures"),
    "field": ("Evolve spatial field", "grow and train a compact network shared across spatial sites"),
    "spatial": ("Evolve spatial graph", "grow neuron circuits, their placements, and their connection rules"),
    "direct": ("Evolve dense network", "grow and train a task-specific flattened topology"),
    "composition": ("Compose modules", "wire reusable modules with trainable glue"),
    "cross_validation": ("Validate support folds", "test whether a fresh fit predicts omitted support examples"),
    "decompose": ("Decompose", "split the task into valid subtasks and solve them recursively"),
    "decompose_first": ("Decompose first", "split an oversized task before attempting a flat network"),
    "query": ("Held-out query", "score the best support-reportable executable candidate once"),
    "persist": ("Persist result", "retain a solution or useful stepping stone for later tasks"),
    "time_budget": ("Deadline", "stop work cleanly when the task allowance is exhausted"),
    "shutdown": ("Graceful stop", "finish the current safe step and persist the run"),
}

STATUS_REASONS = {
    "evaluated": "evaluated",
    "no_executable_champion": "no executable champion was available",
    "evaluation_unavailable": "evaluation did not produce a valid measurement",
    "query_split_unavailable": "the task has no usable held-out query split",
    "time_limit_before_evaluation": "the deadline arrived before held-out evaluation",
    "shutdown_before_evaluation": "the run was stopped before held-out evaluation",
    "not_reached": "the stage was not reached",
    "task_crashed": "the task was interrupted before evaluation completed",
    "legacy_missing": "not recorded by this run schema",
}


def _duration(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, remainder = divmod(round(seconds), 60)
    return f"{minutes}m {remainder:02d}s"


def _accuracy(value: float | None, status: str, style: str) -> Text:
    if value is not None:
        return Text(f"{value:.4f}", style=style)
    reason = STATUS_REASONS.get(status, status.replace("_", " "))
    return Text(f"N/A — {reason}", style="bold yellow")


def _accuracy_with_counts(value: float | None, status: str, style: str, metrics: dict[str, float], split: str) -> Text:
    rendered = _accuracy(value, status, style)
    valid_cells = metrics.get(f"{split}_valid_cells")
    correct_cells = metrics.get(f"{split}_correct_cells")
    total_examples = metrics.get(f"{split}_total_examples")
    exact_examples = metrics.get(f"{split}_exact_examples")
    if value is not None and valid_cells is not None and correct_cells is not None:
        rendered.append(f" — {int(correct_cells)}/{int(valid_cells)} valid cells", style="dim")
    if value is not None and total_examples is not None and exact_examples is not None:
        rendered.append(f" · {int(exact_examples)}/{int(total_examples)} exact grids", style="dim")
    return rendered


class RuntimeDisplay:
    """
    Rich renderer used by the trial and orchestrator.
    """

    def __init__(self, console: Console, *, verbose: bool = False) -> None:
        self.console = console
        self.verbose = verbose
        self._active_stage: str | None = None
        self._provisional_support: float | None = None

    def enable(self, live_status: bool = True) -> None:
        if live_status:
            BOARD.enable(self.console)

    def close(self) -> None:
        BOARD.close()

    @property
    def active_stage(self) -> str | None:
        return self._active_stage

    @property
    def provisional_support(self) -> float | None:
        return self._provisional_support

    def task_started(self, cursor: int, total: int, rung: int, name: str) -> None:
        self._active_stage = None
        self._provisional_support = None
        BOARD.task(cursor, total, rung, name)
        if self.verbose:
            self.console.print(Rule(Text(f"Task {cursor}/{total} · rung {rung} · {name}", style="bold cyan"), style="cyan"))

    def stage_started(self, stage: str, *, detail: str = "", phase: str | None = None, shared_generation: int | None = None) -> None:
        label, concept = STAGES.get(stage, (stage.replace("_", " ").title(), detail))
        self._active_stage = label
        BOARD.stage(label, detail or concept, phase=phase, shared_generation=shared_generation)

    def generation(self, strategy: str, generation: int, best_fitness: float, support_accuracy: float, mean_fitness: float, *, depth: int = 0) -> None:
        label = STAGES.get(strategy, (strategy, ""))[0]
        self._active_stage = label
        if depth == 0:
            self._provisional_support = support_accuracy if self._provisional_support is None else max(self._provisional_support, support_accuracy)
        BOARD.generation(label, generation, best_fitness, support_accuracy, mean_fitness, depth=depth)

    def stage_result(
        self,
        stage: str,
        outcome: str,
        detail: str,
        *,
        seconds: float | None = None,
        depth: int = 0,
        support_accuracy: float | None = None,
    ) -> None:
        label, concept = STAGES.get(stage, (stage.replace("_", " ").title(), ""))
        self._active_stage = label
        if support_accuracy is not None and depth == 0:
            self._provisional_support = support_accuracy if self._provisional_support is None else max(self._provisional_support, support_accuracy)
        symbol = {"accepted": "✓", "hit": "✓", "saved": "✓", "continue": "→", "miss": "·", "skipped": "·", "failed": "×", "unavailable": "!"}.get(outcome, "•")
        prefix = f"{'  ' * depth}{symbol}"
        score_label = "support" if depth == 0 else "subtask support"
        score = f" · {score_label} {support_accuracy:.4f}" if support_accuracy is not None else ""
        timing = f" · {_duration(seconds)}" if seconds is not None else ""
        row = activity_text(f"{prefix} {label} · {detail or concept}{score}{timing}")
        BOARD.message(label, row, support_accuracy=support_accuracy, depth=depth)
        if self.verbose:
            row.no_wrap = False
            row.overflow = "fold"
            self.console.print(row)

    def query_result(self, value: float | None, status: str, *, seconds: float | None = None, depth: int = 0) -> None:
        if value is not None:
            self.stage_result("query", "accepted", f"query accuracy {value:.4f}", seconds=seconds, depth=depth)
        else:
            self.stage_result("query", "unavailable", STATUS_REASONS.get(status, status.replace("_", " ")), seconds=seconds, depth=depth)

    def task_finished(
        self,
        cursor: int,
        total: int,
        rung: int,
        name: str,
        attempt: Any,
        *,
        solved: bool,
        task_seconds: float,
        new_library_keys: list[str],
        library_size: int,
    ) -> None:
        outcome = getattr(attempt, "outcome", "unknown")
        failure_stage = getattr(attempt, "failure_stage", None)
        if solved:
            reason = "accepted executable champion"
        elif failure_stage == "time_budget":
            reason = "task deadline reached"
        elif failure_stage == "shutdown_requested":
            reason = "a graceful stop was requested"
        elif failure_stage == "parent_re_evolve":
            reason = "subtasks solved, but the recomposed parent stayed below threshold"
        elif isinstance(failure_stage, str) and failure_stage.startswith("subtask:"):
            reason = f"required subtask failed: {failure_stage.removeprefix('subtask:')}"
        elif getattr(attempt, "support_status", None) == "no_executable_champion":
            reason = "no strategy produced an executable champion"
        elif getattr(attempt, "validation_status", None) in {"failed", "inconclusive"}:
            reason = f"best executable champion did not clear support-fold validation ({attempt.validation_status})"
        elif getattr(attempt, "acceptance_reason", None) == "distillation_failed" or (
            getattr(attempt, "report_strategy", None) == "routed"
            and (getattr(attempt, "strategy_metrics", None) or {}).get("distilled_score", 1.0) < (getattr(attempt, "strategy_metrics", None) or {}).get("router_score", 0.0)
        ):
            reason = "no accepted reusable solution — router distillation failed"
        else:
            reason = "best executable champion remained below the acceptance threshold"

        grid = Table.grid(padding=(0, 2))
        grid.add_column(min_width=25)
        grid.add_column(ratio=1)
        outcome_style = "bold green" if solved else "bold red"
        grid.add_row("Outcome", Text(f"{outcome} — {reason}", style=outcome_style))
        strategy_metrics = getattr(attempt, "strategy_metrics", None) or {}
        if not solved and "router_score" in strategy_metrics and "distilled_score" in strategy_metrics:
            threshold = getattr(attempt, "acceptance_threshold", None)
            required = f" · requires {threshold:.4f}" if threshold is not None else ""
            grid.add_row("Live router support", f"{strategy_metrics['router_score']:.4f}")
            grid.add_row("Distilled candidate support", f"{strategy_metrics['distilled_score']:.4f}{required}")
        task_metrics = getattr(attempt, "task_metrics", None) or {}
        for split, label, color in (("support", "SUPPORT QUALITY", "bright_cyan"), ("query", "HELD-OUT QUALITY", "bright_magenta")):
            if split not in (getattr(attempt, "quality", None) or {}) and f"{split}_quality" not in task_metrics:
                continue
            evidence = (getattr(attempt, "quality", None) or {}).get(split) or quality_evidence(task_metrics, split)
            if evidence["value"] is not None:
                detail = Text(f"{evidence['value']:.4f}", style="bold yellow")
                detail.append(f" · {evidence['name']} · {evidence['status'].replace('_', ' ')}", style=color)
                if evidence.get("baseline") is not None:
                    detail.append(f" · baseline {evidence['baseline']:.4f} · gain {evidence['gain_over_baseline']:+.4f}", style=color)
                if evidence.get("observed_classes") is not None:
                    detail.append(f" · {int(evidence['observed_classes'])}/{int(evidence['declared_classes'])} support labels", style=color)
            else:
                detail = Text(f"N/A · {evidence['status'].replace('_', ' ')}", style=color)
            grid.add_row(Text(label, style=f"bold {color}"), detail)
        if getattr(attempt, "acceptance_scope", None) == "observed_labels":
            grid.add_row("Acceptance scope", f"observed support labels {getattr(attempt, 'observed_labels', [])}")
        has_quality = bool(getattr(attempt, "quality", None)) or "support_quality" in task_metrics or "query_quality" in task_metrics
        support_style = "dim" if has_quality else "bold bright_cyan"
        query_style = "dim" if has_quality else "bold bright_magenta"
        grid.add_row(
            Text("SELECTED SUPPORT ACCURACY" if solved else "BEST REPORTABLE SUPPORT ACCURACY", style=support_style),
            _accuracy_with_counts(
                getattr(attempt, "support_accuracy", None),
                getattr(attempt, "support_status", "legacy_missing"),
                support_style,
                getattr(attempt, "task_metrics", None) or {},
                "support",
            ),
        )
        grid.add_row(
            Text("HELD-OUT QUERY ACCURACY", style=query_style),
            _accuracy_with_counts(
                getattr(attempt, "query_accuracy", None),
                getattr(attempt, "query_status", "legacy_missing"),
                query_style,
                getattr(attempt, "task_metrics", None) or {},
                "query",
            ),
        )
        validation_status = getattr(attempt, "validation_status", "not_run")
        if validation_status == "exhaustive":
            grid.add_row("Validation", "complete Boolean input domain verified")
        elif validation_status != "not_run":
            validation_metrics = getattr(attempt, "validation_metrics", None) or {}
            passed = int(validation_metrics.get("cv_folds_passed", 0.0))
            completed = int(validation_metrics.get("cv_folds_completed", 0.0))
            if validation_metrics.get("validation_policy_version", 0) >= 2:
                grid.add_row("Selected-path support folds", f"{validation_status} · {completed} folds · pooled quality {validation_metrics.get('cv_quality', 0):.4f}")
            else:
                grid.add_row("Selected-path support folds", f"{validation_status} · {passed}/{completed} folds passed")
        diagnostic = getattr(attempt, "diagnostic_observation", None) or {}
        if diagnostic and getattr(attempt, "support_accuracy", None) is None:
            diagnostic_label = "subtask" if diagnostic.get("executable") else "router"
            grid.add_row(
                "Best diagnostic",
                f"{float(diagnostic['score']):.4f} {diagnostic.get('metric')} · {diagnostic_label} {diagnostic.get('task')} at depth {diagnostic.get('depth')}",
            )
        strategy = getattr(attempt, "strategy", None) or "none"
        if strategy in {"time_budget", "shutdown"}:
            grid.add_row("Selected path", "none — no executable parent champion")
            grid.add_row("Stopped during", "task deadline" if strategy == "time_budget" else "graceful shutdown")
        else:
            work = getattr(attempt, "strategy_work", None)
            label = STAGES.get(strategy, (strategy, ""))[0]
            grid.add_row("Selected path", label if work else f"{label} · {getattr(attempt, 'generations', 0)} generations")
            if work:
                grid.add_row("Shared generations", f"{getattr(attempt, 'generations', 0)} total · {getattr(attempt, 'refine_generations', 0)} refinement")
                grid.add_row(
                    "Strategy work",
                    " · ".join(f"{name}: {int(row.get('generations', 0))} generations / {int(row.get('preparation_steps', 0))} preparation" for name, row in work.items()),
                )
        report_strategy = getattr(attempt, "report_strategy", None)
        if report_strategy is not None:
            report_label = STAGES.get(report_strategy, (str(report_strategy).replace("_", " ").title(), ""))[0]
            report_representation = getattr(attempt, "report_representation", None)
            representation_detail = f" · {report_representation}" if report_representation and report_representation != report_strategy else ""
            grid.add_row("Held-out evaluated path", f"{report_label}{representation_detail}")
        if solved and new_library_keys:
            persistence = f"saved {len(new_library_keys)} new entr{'y' if len(new_library_keys) == 1 else 'ies'}"
        elif not solved and getattr(attempt, "library_key", None):
            persistence = "saved a below-threshold stepping stone"
        elif solved:
            persistence = "solved for this run; no new library entry"
        else:
            strategy_metrics = getattr(attempt, "strategy_metrics", None) or {}
            if report_strategy == "routed" and "distilled_score" in strategy_metrics and strategy_metrics.get("distilled_score", 0.0) < strategy_metrics.get("router_score", 0.0):
                persistence = "nothing retained — live router candidate did not distill"
            elif failure_stage == "time_budget":
                persistence = "nothing retained — no persistable candidate completed verification"
            else:
                persistence = "nothing retained — no candidate cleared retention policy"
        grid.add_row("Persistence", f"{persistence} · library size {library_size}")
        if getattr(attempt, "phase", None):
            grid.add_row("Search phase", attempt.phase)
        complexity = (getattr(attempt, "size_metrics", None) or {}).get("champion_expanded_complexity")
        if complexity is not None:
            grid.add_row("Expanded complexity", str(int(complexity)))
        strategy_metrics = getattr(attempt, "strategy_metrics", None) or {}
        expired = int(strategy_metrics.get("router_vertices_expired", 0.0))
        revived = int(strategy_metrics.get("router_vertices_revived", 0.0))
        retired = int(strategy_metrics.get("library_inactivity_retired", 0.0))
        if expired or revived or retired:
            details = []
            if expired:
                details.append(f"removed {expired} dormant expert{'s' if expired != 1 else ''}")
            if revived:
                details.append(f"revived {revived}")
            if retired:
                details.append(f"tombstoned {retired} long-idle entr{'ies' if retired != 1 else 'y'}")
            grid.add_row("Overmind upkeep", " · ".join(details))

        timing = Tree(Text(f"Timing · {_duration(task_seconds)} total", style="bold"), guide_style="dim")
        lifecycle = getattr(attempt, "lifecycle_seconds", None) or {}
        for phase, seconds in lifecycle.items():
            timing.add(f"{phase.replace('_', ' ').title()}: {_duration(float(seconds))}")
        stages = timing.add("Strategy detail (included above)") if lifecycle else timing
        for stage, seconds in (getattr(attempt, "stage_seconds", None) or {}).items():
            label = STAGES.get(stage, (stage.replace("_", " ").title(), ""))[0]
            inclusive = " (includes recursive work)" if stage in {"decompose", "decompose_first"} else ""
            state = (getattr(attempt, "strategy_status", None) or {}).get(stage, {})
            if state.get("status") in {"skipped", "not_reached"}:
                stages.add(f"{label}: {state['status'].replace('_', ' ')} — {state.get('reason', '')}")
                continue
            if state.get("status") == "preparing":
                inclusive += " (preparation; no generation completed)"
            stages.add(f"{label}: {_duration(float(seconds))}{inclusive}")
        body = Group(grid, Text(), timing)
        border = "green" if solved else "red"
        self.console.print(Panel(body, title=f"Task {cursor}/{total} · rung {rung} · {name}", border_style=border, padding=(1, 2)))

    def task_interrupted(self, name: str, error: BaseException, *, support_accuracy: float | None, active_stage: str | None, elapsed: float) -> None:
        grid = Table.grid(padding=(0, 2))
        grid.add_row("Active stage", active_stage or "task setup")
        grid.add_row(Text("BEST REPORTABLE SUPPORT ACCURACY", style="bold bright_cyan"), _accuracy(support_accuracy, "task_crashed", "bold bright_cyan"))
        grid.add_row(Text("HELD-OUT QUERY ACCURACY", style="bold bright_magenta"), _accuracy(None, "task_crashed", "bold bright_magenta"))
        grid.add_row("Interruption", f"{type(error).__name__}: {error}")
        grid.add_row("Elapsed", _duration(elapsed))
        self.console.print(Panel(grid, title=f"Interrupted · {name}", border_style="red"))

    def run_finished(self, task_records: list[dict[str, Any]], *, seconds: float, library_size: int, status: str = "done") -> None:
        outcomes = Counter(record.get("outcome", "unknown") for record in task_records)
        table = Table.grid(padding=(0, 2))
        table.add_row("Tasks completed", str(len(task_records)))
        table.add_row("Outcomes", " · ".join(f"{name} {count}" for name, count in sorted(outcomes.items())) or "none")
        table.add_row("Elapsed", _duration(seconds))
        table.add_row("Library size", str(library_size))
        stopped = status in {"stopped", "time_limit"}
        title = "Run time limit reached" if status == "time_limit" else "Run stopped gracefully" if stopped else "Run complete"
        self.console.print(Panel(table, title=title, border_style="yellow" if stopped else "green"))


class NullRuntimeDisplay:
    """Drop-in no-op for isolated unit construction."""

    active_stage = None
    provisional_support = None

    def __getattr__(self, _name: str):
        return lambda *args, **kwargs: None


NULL_DISPLAY = NullRuntimeDisplay()

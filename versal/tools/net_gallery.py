"""render: render library networks and the routed overmind after the fact.

    uv run render                                  # one <key>.png per entry -> library/images/
    uv run render --images renders/ --gallery      # custom dir, plus a single contact-sheet PNG
    uv run render --overmind                       # also (re)render the routed model
    uv run render --results-run results/<run>      # also refresh historical task PNGs
    uv run render --results-run results/<run> --results-only
    uv run render --config configs/preflight.toml --metadata-overmind --images /tmp/versal-overmind-preview
    uv run render --config configs/preflight.toml --overmind-only --cold-overmind --images /tmp/versal-overmind-preview

Everything goes through `versal.rendering`, so nested networks expand into callout boxes across the
top of each image and a broken entry degrades to a labeled box instead of killing the batch.
"""

import argparse
from pathlib import Path
from typing import Any

from versal.library import ModuleLibrary
from versal.reference_depth import DEFAULT_MAX_INLINE_DEPTH, configured_max_inline_depth
from versal.rendering import DEFAULT_NODE_BUDGET, render_entry, render_library_gallery
from versal.utils.logging import Logger

console = Logger.get_console()


def _depth_kwargs(max_inline_depth: int) -> dict[str, int]:
    """Keep legacy/default call seams intact while forwarding non-default configured limits."""
    return {} if max_inline_depth == DEFAULT_MAX_INLINE_DEPTH else {"max_inline_depth": max_inline_depth}


def _router_service(library: ModuleLibrary, *, max_inline_depth: int, **kwargs: Any) -> Any:
    """Construct through the legacy signature at the default while forwarding configured overrides."""
    from versal.routing import RouterService

    if max_inline_depth == DEFAULT_MAX_INLINE_DEPTH:
        return RouterService(library, **kwargs)
    return RouterService(library, max_inline_depth=max_inline_depth, **kwargs)


def resolve_library_root(library: str | None, config: str | None) -> tuple[Path, dict[str, Any] | None]:
    """Resolve the explicit library, then the config library, then the canonical default."""
    runtime = None
    if config is not None:
        from versal.utils.config import Config

        runtime = Config(conf_path=config).current
    configured = (runtime or {}).get("orchestrator", {}).get("library_dir")
    return Path(library or configured or "library"), runtime


def render_all_entries(
    library: ModuleLibrary,
    directory: Path,
    *,
    include_retired: bool = False,
    include_dependencies: bool = True,
    node_budget: int = DEFAULT_NODE_BUDGET,
    max_inline_depth: int = DEFAULT_MAX_INLINE_DEPTH,
) -> list[dict[str, Any]]:
    """One full-size PNG per selected entry into `directory`; one row per entry, never raises."""
    rows: list[dict[str, Any]] = []
    for summary in library.summaries(include_retired=include_retired, include_dependencies=include_dependencies):
        key = summary["key"]
        row: dict[str, Any] = {"key": key, "entry_type": summary["entry_type"], "level": summary["level"]}
        try:
            path = render_entry(
                directory / f"{key}.png",
                library.load(key),
                library=library,
                node_budget=node_budget,
                **_depth_kwargs(max_inline_depth),
            )
            row.update(status="OK", path=str(path))
        except Exception as error:
            row.update(status=f"FAIL:{type(error).__name__}", path="")
        rows.append(row)
    return rows


def refresh_results_run(
    library: ModuleLibrary,
    run_directory: Path,
    *,
    max_inline_depth: int = DEFAULT_MAX_INLINE_DEPTH,
) -> list[dict[str, str]]:
    """Rebuild task network/speciation PNGs from durable JSON plus current library payloads.

    Each artifact is independent: malformed or missing source data leaves its previous PNG intact
    and records a failure row instead of aborting the rest of the run refresh.
    """
    import json

    from versal import rendering, results
    from versal.evolution.composition import comp_from_dict
    from versal.evolution.genome import genome_from_dict
    from versal.library import COMPOSITION, MODULE

    rows: list[dict[str, str]] = []
    for directory in sorted(run_directory.glob("task_*")):
        if not directory.is_dir():
            continue
        row = {"task": directory.name, "net": "SKIP", "speciation": "SKIP"}
        task_cursor = directory.name.removeprefix("task_")
        try:
            stats = json.loads((directory / "stats.json").read_text())
            task_cursor = str(stats.get("task_cursor", task_cursor))
            key = str(stats["library"]["net_key"])
            entry = library.load(key)
            title = f"orchestrated task {task_cursor}: {entry.entry_type} {entry.key}"
            if entry.entry_type == MODULE:
                rendering.render_network(
                    directory,
                    genome_from_dict(entry.payload),
                    title=title,
                    library=library,
                    max_inline_depth=max_inline_depth,
                )
            elif entry.entry_type == COMPOSITION:
                rendering.render_composition_network(
                    directory,
                    comp_from_dict(entry.payload),
                    title=title,
                    library=library,
                    max_inline_depth=max_inline_depth,
                )
            else:
                raise ValueError(f"unknown library entry type {entry.entry_type!r}")
            row["net"] = "OK"
        except Exception as error:
            row["net"] = f"FAIL:{type(error).__name__}"

        try:
            from versal.checkpoint import read_checkpoint

            checkpoint = read_checkpoint(directory)
            raw_history = checkpoint["loop_state"]["module_species_history"]
            history = [{int(species_id): int(count) for species_id, count in snapshot.items()} for snapshot in raw_history]
            results.render_speciation(directory, history, title=f"module species through task {task_cursor}")
            row["speciation"] = "OK"
        except Exception as error:
            row["speciation"] = f"FAIL:{type(error).__name__}"
        rows.append(row)
    return rows


def _metadata_pathways(ordered_names: list[str], transitions: dict[str, dict[str, float]], *, per_vertex: int = 3, floor: float = 1e-3) -> list[tuple[int, int, float]]:
    """Normalize persisted transition traffic using the live router's portrait policy."""
    index_of = {name: index for index, name in enumerate(ordered_names)}
    raw = {
        (index_of[source], index_of[target]): float(weight)
        for source, targets in transitions.items()
        if source in index_of
        for target, weight in targets.items()
        if target in index_of and float(weight) > 0.0
    }
    if not raw:
        return []
    peak = max(raw.values())
    by_source: dict[int, list[tuple[int, int, float]]] = {}
    for (source, target), weight in raw.items():
        normalized = weight / peak
        if normalized >= floor:
            by_source.setdefault(source, []).append((source, target, normalized))
    return [edge for edges in by_source.values() for edge in sorted(edges, key=lambda edge: -edge[2])[:per_vertex]]


def render_overmind_from_metadata(
    library: ModuleLibrary,
    metadata_path: Path,
    out_path: Path,
    *,
    max_inline_depth: int = DEFAULT_MAX_INLINE_DEPTH,
) -> Path:
    """
    Render persisted traffic and saved solution paths without loading router tensors.
    """
    import json

    from versal.rendering import OvermindVertex, OvermindView, overmind_vertex_label, render_overmind
    from versal.rendering_solutions import collect_solution_paths
    from versal.routing import mean_firing_step, overmind_vertex_order, sanitize_key

    meta = json.loads(metadata_path.read_text())
    summaries = {summary["key"]: summary for summary in library.summaries(include_retired=True)}
    original_order = [str(key) for key in meta.get("vertex_keys", []) if str(key) in summaries]
    key_by_name = {sanitize_key(key): key for key in original_order}
    latent_order = list(key_by_name)
    retired = {name for name, key in key_by_name.items() if summaries[key].get("retired", False)}
    for key in sorted(str(key) for key in (meta.get("evicted") or {}) if str(key) in summaries):
        name = sanitize_key(key)
        if name in key_by_name:
            continue
        key_by_name[name] = key
        latent_order.append(name)
        retired.add(name)
    step_usage = {str(name): [float(value) for value in values] for name, values in meta.get("step_usage_totals", {}).items()}
    ordered_names = overmind_vertex_order(latent_order, retired, step_usage)

    usage = {str(name): float(value) for name, value in meta.get("usage_totals", {}).items()}
    total_usage = sum(usage.values()) or 1.0
    entry_raw = {name: values[0] for name, values in step_usage.items() if values}
    exit_raw = {name: values[-1] for name, values in step_usage.items() if values}
    if not entry_raw:
        entry_raw = dict(usage)
        exit_raw = dict(usage)
    entry_peak = max(entry_raw.values(), default=0.0) or 1.0
    exit_peak = max(exit_raw.values(), default=0.0) or 1.0
    rank = {name: index for index, name in enumerate(latent_order)}

    vertices = []
    for name in ordered_names:
        key = key_by_name[name]
        is_retired = name in retired
        route_evicted = key in (meta.get("evicted") or {})
        share = usage.get(name, 0.0) / total_usage
        try:
            stone = bool(library.load(key).provenance.get("stepping_stone", False))
        except KeyError:
            stone = False
        vertices.append(
            OvermindVertex(
                key=key,
                label=overmind_vertex_label(key, usage=share, stepping_stone=stone, retired=bool(summaries[key].get("retired", False)), route_evicted=route_evicted),
                retired=is_retired,
                usage=share,
                entry_share=entry_raw.get(name, 0.0) / entry_peak,
                exit_share=exit_raw.get(name, 0.0) / exit_peak,
                mean_step=mean_firing_step(step_usage.get(name, [])),
                embedding_rank=rank[name],
                stepping_stone=stone,
            )
        )

    def surface_keys(field: str) -> list[str]:
        return [str(item.get("key", "")) if isinstance(item, dict) else str(item) for item in meta.get(field, [])]

    view = OvermindView(
        vertices=vertices,
        input_signatures=surface_keys("input_adapter_keys"),
        output_signatures=surface_keys("output_head_keys"),
        d_model=int(meta["d_model"]),
        top_k=int(meta["top_k"]),
        max_steps=int(meta["max_steps"]),
        pathways=_metadata_pathways(ordered_names, meta.get("transition_totals", {})),
        traffic_observed=bool(meta.get("step_usage_totals") or meta.get("transition_totals")),
        solution_paths=collect_solution_paths(library),
    )
    return render_overmind(out_path, view, library=library, **_depth_kwargs(max_inline_depth))


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the library: one PNG per entry, optionally a gallery contact sheet.")
    parser.add_argument("--library", default=None, help="library dir to render (default: [orchestrator] library_dir from --config, else library)")
    parser.add_argument("--images", default=None, help="per-entry output dir (default: <library>/images)")
    parser.add_argument("--gallery", nargs="?", const="__default__", default=None, help="also write a contact-sheet PNG (default path: <library>/gallery.png)")
    parser.add_argument("--overmind", action="store_true", help="also render full-history and current-only overmind portraits from <library>/router state")
    parser.add_argument("--overmind-only", action="store_true", help="render only overmind.png and overmind_pruned.png; implies --overmind and skips entry/gallery renders")
    parser.add_argument("--metadata-overmind", action="store_true", help="render only both overmind portraits from router metadata, without loading router_state.pt")
    parser.add_argument("--cold-overmind", action="store_true", help="ignore persisted router state and render the current library with an untrained router")
    parser.add_argument("--config", default=None, help="run config that selects the default library and shapes a cold overmind portrait")
    parser.add_argument("--results-run", type=Path, default=None, help="also refresh task net/speciation PNGs under this historical run directory")
    parser.add_argument("--results-only", action="store_true", help="refresh only --results-run task PNGs; skip library entry, gallery, and overmind renders")
    parser.add_argument("--columns", type=int, default=16, help="gallery columns")
    parser.add_argument("--include-retired", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--include-dependencies", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    if args.overmind_only or args.metadata_overmind:
        args.overmind = True
        args.overmind_only = True
    if args.metadata_overmind and args.cold_overmind:
        parser.error("--metadata-overmind cannot be combined with --cold-overmind")
    if args.cold_overmind and not args.overmind:
        parser.error("--cold-overmind requires --overmind or --overmind-only")
    if args.overmind_only and args.gallery is not None:
        parser.error("--overmind-only cannot be combined with --gallery")
    if args.results_only and args.results_run is None:
        parser.error("--results-only requires --results-run")
    if args.results_only and (args.overmind or args.gallery is not None):
        parser.error("--results-only cannot be combined with overmind or gallery rendering")

    library_root, runtime = resolve_library_root(args.library, args.config)
    max_inline_depth = configured_max_inline_depth(runtime or {})
    if not library_root.exists():
        console.print(f"[red]no library at {library_root}[/red] (point --library at a library dir)")
        return
    library = ModuleLibrary(library_root)

    images_dir = Path(args.images) if args.images else library_root / "images"
    rows = (
        []
        if args.overmind_only or args.results_only
        else render_all_entries(
            library,
            images_dir,
            include_retired=args.include_retired,
            include_dependencies=args.include_dependencies,
            **_depth_kwargs(max_inline_depth),
        )
    )

    gallery_note = ""
    if args.gallery is not None:
        gallery_path = library_root / "gallery.png" if args.gallery == "__default__" else Path(args.gallery)
        render_library_gallery(
            library,
            gallery_path,
            columns=args.columns,
            include_retired=args.include_retired,
            include_dependencies=args.include_dependencies,
            **_depth_kwargs(max_inline_depth),
        )
        gallery_note = f" | gallery -> {gallery_path}"

    if args.overmind:
        router_dir = library_root / "router"
        router_meta = router_dir / "router_meta.json"

        if args.metadata_overmind:
            if not router_meta.exists():
                console.print(f"[red]no router metadata at {router_meta}[/red] (use --cold-overmind for a structural portrait)")
                return
            render_overmind_from_metadata(library, router_meta, images_dir / "overmind.png", **_depth_kwargs(max_inline_depth))
            gallery_note += f" | overmind (metadata) -> {images_dir / 'overmind.png'}"
        elif not args.cold_overmind and router_meta.exists():
            import json

            meta = json.loads(router_meta.read_text())
            service = _router_service(
                library,
                max_inline_depth=max_inline_depth,
                d_model=int(meta["d_model"]),
                top_k=int(meta["top_k"]),
                max_steps=int(meta["max_steps"]),
                adapter_rank=int(meta.get("adapter_rank", 0)),
                halting=bool(meta.get("halting", False)),
                edge_bias=bool(meta.get("edge_bias", False)),
                persist_dir=router_dir,
                image_dir=images_dir,
            )
            service._rendered_signature = None  # force a render even if the structure is unchanged
            service.render_overmind()
            gallery_note += f" | overmind -> {images_dir / 'overmind.png'}"
        else:
            # A cold portrait reads the current library but never loads or writes router state. Keep
            # image_dir unset during sync so adding experts cannot trigger an implicit first render.
            from versal.utils.config import Config

            cold_runtime = runtime or Config().current
            routed = cold_runtime.get("orchestrator", {}).get("routed", {})
            service = _router_service(
                library,
                max_inline_depth=configured_max_inline_depth(cold_runtime),
                d_model=int(routed.get("d_model", 64)),
                top_k=int(routed.get("top_k", 2)),
                max_steps=int(routed.get("max_steps", 4)),
                adapter_rank=int(routed.get("adapter_rank", 0)),
                halting=bool(routed.get("halting", False)),
                edge_bias=bool(routed.get("edge_bias", False)),
                persist_dir=None,  # read-only: a portrait must never mint router state
                image_dir=None,
            )
            service.sync(include_compositions=bool(routed.get("include_compositions", True)), exclude_temporal=bool(routed.get("exclude_temporal", True)))
            if service.net._vertex_order:
                service.image_dir = images_dir
                service.render_overmind()
                reason = "persisted router state ignored" if args.cold_overmind else f"no router state at {router_dir}"
                console.print(f"[yellow]{reason}[/yellow]: rendered a COLD portrait (no trained gate or observed traffic)")
                gallery_note += f" | overmind (cold) -> {images_dir / 'overmind.png'}"
            else:
                console.print(f"[yellow]no router state at {router_dir}[/yellow] and no routable entries in the library (nothing to portrait)")

    result_rows = refresh_results_run(library, args.results_run, **_depth_kwargs(max_inline_depth)) if args.results_run is not None else []

    from rich.table import Table

    table = Table(title=f"render: {library_root} ({len(library)} entries) -> {images_dir}{gallery_note}")
    columns = ["key", "entry_type", "level", "status", "path"]
    for column in columns:
        table.add_column(column)
    for row in rows:
        table.add_row(*(str(row.get(column, "")) for column in columns))
    console.print(table)
    if result_rows:
        result_table = Table(title=f"historical render refresh: {args.results_run}")
        result_columns = ["task", "net", "speciation"]
        for column in result_columns:
            result_table.add_column(column)
        for row in result_rows:
            result_table.add_row(*(row[column] for column in result_columns))
        console.print(result_table)


if __name__ == "__main__":
    main()

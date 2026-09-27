"""Recursive network rendering with a pure semantic-spec builder and hybrid raster/vector draw.

Missing, cyclic, or oversized references degrade to labeled opaque boxes; rendering is never part
of experiment correctness.
"""

import math
import os
import tempfile
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from versal.evolution.composition import CompNodeKind, CompositionGenome, comp_from_dict, comp_topological_order
from versal.evolution.genome import Genome, NodeKind, genome_from_dict, macro_implied_edges, make_acyclic, topological_order
from versal.library import COMPOSITION, MODULE, LibraryEntry, ModuleLibrary
from versal.motifs import FORWARD_EDGE, MACRO_EDGE, RECURRENT_EDGE, MotifRecord, NodeLabel
from versal.reference_depth import DEFAULT_MAX_INLINE_DEPTH
from versal.rendering_solutions import SolutionPath

# async rendering
# Every RUNTIME render site (admission net portraits, speciation plots, the overmind portrait)
# funnels through `submit_render` so matplotlib's pyplot state only ever runs on ONE thread (pyplot
# is not thread-safe). Async mode ([run] render_async) moves renders off the run loop (a big
# admission PNG takes seconds); `flush_renders` joins before artifact upload, before library GC
# (which deletes images), and at run end. An async render failure logs and is dropped: a portrait
# is observability, never run state. Sync mode (the default) is byte-identical to before.
_RENDER_EXECUTOR: Any = None
_PENDING_RENDERS: list[Any] = []


def enable_async_rendering() -> None:
    global _RENDER_EXECUTOR
    if _RENDER_EXECUTOR is None:
        from concurrent.futures import ThreadPoolExecutor

        _RENDER_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="render")


def submit_render(render: Callable[..., object], *args: Any, **kwargs: Any) -> None:
    if _RENDER_EXECUTOR is None:
        render(*args, **kwargs)
        return

    def _safe() -> None:
        try:
            render(*args, **kwargs)
        except Exception as error:
            from versal.utils.logging import Logger

            Logger.get_logger().warning("async render failed: %s: %s", type(error).__name__, error)

    _PENDING_RENDERS.append(_RENDER_EXECUTOR.submit(_safe))


def flush_renders() -> None:
    global _PENDING_RENDERS
    pending, _PENDING_RENDERS = _PENDING_RENDERS, []
    for future in pending:
        future.result()


THEME: dict[str, Any] = {
    "background": "#10131a",
    "panel_even": "#151b23",
    "panel_odd": "#1b1d2b",
    "panel_opaque": "#202332",
    "container_edge": "#34394e",
    "label": "#8b93b5",
    "title": "#c8cede",
    "edge_forward": "#6fd08c",
    "edge_positive": "#6fd08c",
    "edge_negative": "#d9775b",
    "edge_mixed": "#7d86a3",
    "edge_recurrent": "#e0af68",
    "edge_macro": "#bb9af7",
    "edge_glue": "#6fd08c",
    "edge_callout": "#f29d49",
    "edge_pathway": "#f2cc60",  # observed expert-to-expert routing traffic in the overmind
    "edge_entry": "#7aa2f7",  # overmind input feed (step-0 gate mass); echoes the input-node hue
    "edge_exit": "#f7768e",  # overmind output feed (final-step gate mass); echoes the output-node hue
    "node_input": "#7aa2f7",
    "node_bias": "#566190",
    "node_output": "#f7768e",
    "node_module": "#bb9af7",
    "node_anchor": "#f2cc60",
    "hidden_colors": ("#6fd08c", "#69bfc1", "#bb9af7"),
}

# Compatibility export for callers/tests that named the former renderer-only constant. Runtime
# render entry points now receive the authoritative composition reference-depth policy explicitly.
RENDER_MAX_DEPTH = DEFAULT_MAX_INLINE_DEPTH
DEFAULT_NODE_BUDGET = 1500
GALLERY_NODE_BUDGET = 400

_H_GAP = 1.6
_V_GAP = 0.7
_PAD = 0.9
_CALLOUT_GAP = 1.4  # vertical clearance between the host network and the callout band
_NETWORK_ANCHOR_INSET = 0.3
_MAX_COLUMN_NODES = 64  # a layer taller than this wraps into a near-square block of sub-columns
_MAX_STRAIGHT_EDGES = 4_000  # cap overlap opacity before macro fans become solid curtains
_MAX_CURVED_EDGES = 2_000  # larger scenes use tiled density instead of long curve collections
_CLASSIC_FALLBACK_EDGE_LIMIT = 62_000
_DENSITY_WIDTH = 4800
_DENSITY_HEIGHT = 3200
_DENSITY_EDGE_CHUNK = 250_000
_EXPLICIT_EDGE_LIMIT = 512
_HYBRID_MAX_RASTER_DIMENSION = 2048  # working tile, never a cap on the displayed resolution
_HYBRID_MAX_RASTER_PIXELS = 2048 * 2048
_RENDER_DPI = 300
_MAX_RENDER_PIXELS = 36_000_000

_FEED_EDGE_ROLES = frozenset({"routing-entry", "routing-exit"})
_ROUTING_EDGE_ROLES = frozenset({"routing-observed", "routing-potential"})

ResolveFn = Callable[[str], LibraryEntry | None]


@dataclass(slots=True)
class SpecNode:
    x: float
    y: float
    color: str
    size: float = 1.0  # modest relative emphasis within the painter's bounded marker sizes
    marker: str = "o"
    alpha: float = 1.0
    role: str = "node"


@dataclass(slots=True)
class SpecEdge:
    x0: float
    y0: float
    x1: float
    y1: float
    width: float
    color: str
    style: str = "solid"  # "solid" | "dashed"
    curve: float = 0.0  # arc3 rad; 0 draws via the fast LineCollection path
    alpha: float = 0.4
    role: str = "forward"
    magnitude: float = 1.0
    signed_weight: float | None = None
    path_id: str | None = None


@dataclass(slots=True)
class SpecContainer:
    x0: float
    y0: float
    x1: float
    y1: float
    label: str
    depth: int
    opaque: bool = False
    accent: str | None = None
    alpha: float = 1.0


@dataclass(slots=True)
class SpecText:
    """
    Free-standing text in the shared frame (band labels, legend rows). Container labels stay on
    the container; this exists for text that belongs to no box.
    """

    x: float
    y: float
    text: str
    size: float = 8.0  # points, independent of data units, like container labels
    color: str = THEME["label"]
    ha: str = "left"
    va: str = "center"
    alpha: float = 1.0


@dataclass(slots=True)
class RenderSpec:
    nodes: list[SpecNode] = field(default_factory=list)
    edges: list[SpecEdge] = field(default_factory=list)
    containers: list[SpecContainer] = field(default_factory=list)
    texts: list[SpecText] = field(default_factory=list)
    width: float = 1.0
    height: float = 1.0
    flow_label: str | None = None
    recipe_label: str | None = None

    @property
    def node_count(self) -> int:
        return len(self.nodes)


@dataclass(slots=True)
class _LargeRenderMetadata:
    """Honest accounting for one aggregate portrait (kept internal; `render_entry` still returns a path)."""

    node_count: int
    enabled_edge_count: int
    isolated_input_count: int
    rendered_edge_count: int
    semantic_layout_mode: str
    canvas_width: int = _DENSITY_WIDTH
    canvas_height: int = _DENSITY_HEIGHT
    fallback_reason: str | None = None


@dataclass(slots=True)
class _DensityPanel:
    x0: float
    y0: float
    x1: float
    y1: float
    label: str
    node_ids: list[int] = field(default_factory=list)


@dataclass(slots=True)
class _DensityLayout:
    positions: dict[int, tuple[float, float]]
    input_ids: list[int]
    computed_ids: list[int]
    panels: list[_DensityPanel]
    mode: str
    fallback_reason: str | None


@dataclass(slots=True)
class _FlowStats:
    count: int = 0
    magnitude: float = 0.0
    signed: float = 0.0

    def add(self, weight: float) -> None:
        self.count += 1
        self.magnitude += abs(weight)
        self.signed += weight


def library_resolver(library: ModuleLibrary) -> ResolveFn:
    def resolve(key: str) -> LibraryEntry | None:
        try:
            return library.load(key)
        except KeyError:
            return None

    return resolve


# internal recursion


@dataclass(slots=True)
class _Budget:
    remaining: int


@dataclass(slots=True)
class _Built:
    """
    A nested network in LOCAL coordinates (extent [0, width] x [0, height]). The parent translates
    everything at placement. `output_nodes` retains the outer network's concrete outputs so parent
    flow edges leave the computation rather than an arbitrary card point.
    """

    spec: RenderSpec
    label: str = ""
    opaque: bool = False
    output_nodes: list[SpecNode] = field(default_factory=list)
    input_nodes: list[SpecNode] = field(default_factory=list)

    def translate(self, dx: float, dy: float) -> None:
        for node in self.spec.nodes:
            node.x += dx
            node.y += dy
        for edge in self.spec.edges:
            edge.x0 += dx
            edge.y0 += dy
            edge.x1 += dx
            edge.y1 += dy
        for box in self.spec.containers:
            box.x0 += dx
            box.y0 += dy
            box.x1 += dx
            box.y1 += dy
        for text in self.spec.texts:
            text.x += dx
            text.y += dy


@dataclass(slots=True)
class _Item:
    """One placeable node cell in the layered host layout."""

    key: int
    layer: int
    preds: list[int]
    sort_rank: tuple[int, int]


def _layer_shape(count: int) -> tuple[int, int]:
    """(rows, sub_columns) for one layer. A layer taller than _MAX_COLUMN_NODES wraps into a
    near-square block; below the cap it stays a single column, byte-identical to the old layout.
    Wide I/O banks (an ARC output field is 9,000 nodes) would otherwise stretch the frame to
    thousands of units tall while set_aspect("equal") crushes the X axis into a one-pixel line."""
    if count <= _MAX_COLUMN_NODES:
        return count, 1
    rows = math.ceil(math.sqrt(count))
    return rows, math.ceil(count / rows)


def _place_items(items: list[_Item]) -> tuple[dict[int, tuple[float, float]], float, float]:
    """Layered layout: x = layer column, y = stacked with barycenter ordering to reduce crossings.
    Oversized layers wrap into blocks of sub-columns, filled column-major in sort order (a grid
    field stamped in raster order redraws as its grid).

    The frame is [0, width] x [0, height] with every column vertically centered. Returns
    (center positions, width, height)."""
    by_layer: dict[int, list[_Item]] = {}
    for item in items:
        by_layer.setdefault(item.layer, []).append(item)
    layers = sorted(by_layer)
    if not layers:
        return {}, 1.0, 1.0

    pitch = 1.0 + _V_GAP  # node pitch, shared by stacked rows and wrapped sub-columns
    shapes = {k: _layer_shape(len(by_layer[k])) for k in layers}
    col_x: dict[int, float] = {}
    cursor_x = 0.5
    for k in layers:
        col_x[k] = cursor_x
        cursor_x += (shapes[k][1] - 1) * pitch + 1.0 + _H_GAP
    width = cursor_x - 1.0 - _H_GAP + 0.5

    height = max(shapes[k][0] + _V_GAP * (shapes[k][0] - 1) for k in layers)
    centers: dict[int, tuple[float, float]] = {}
    for index, k in enumerate(layers):
        column = by_layer[k]
        if index == 0:
            column.sort(key=lambda item: item.sort_rank)
        else:

            def barycenter(item: _Item) -> float:
                placed = [centers[pred][1] for pred in item.preds if pred in centers]
                return sum(placed) / len(placed) if placed else 0.0

            column.sort(key=barycenter, reverse=True)  # highest predecessor mass lands on top
        rows = shapes[k][0]
        total = rows + _V_GAP * (rows - 1)
        top = height / 2 + total / 2 - 0.5
        for position, item in enumerate(column):
            sub_column, row = divmod(position, rows)
            centers[item.key] = (col_x[k] + sub_column * pitch, top - row * pitch)

    return centers, width, height


def _opaque_built(label: str) -> _Built:
    return _Built(spec=RenderSpec(width=1.6, height=1.2), label=label, opaque=True)


def _entry_size_label(entry: LibraryEntry) -> str:
    nodes = len(entry.payload.get("nodes", []))
    edge_field = "connections" if entry.entry_type == MODULE else "edges"
    edges = len(entry.payload.get(edge_field, []))
    return f"{nodes:,} nodes · {edges:,} edges"


def _place_child(spec: RenderSpec, child: _Built, center: tuple[float, float], depth: int) -> None:
    """Translate a child into the parent frame at `center` and merge it, wrapped in its container."""
    cx, cy = center
    half_w, half_h = child.spec.width / 2, child.spec.height / 2
    child.translate(cx - half_w, cy - half_h)
    spec.nodes.extend(child.spec.nodes)
    spec.edges.extend(child.spec.edges)
    spec.containers.extend(child.spec.containers)
    spec.texts.extend(child.spec.texts)
    spec.containers.append(SpecContainer(cx - half_w - _PAD, cy - half_h - _PAD, cx + half_w + _PAD, cy + half_h + _PAD, label=child.label, depth=depth, opaque=child.opaque))


def _callout_rows(boxes: list[tuple[float, float]], host_width: float, host_height: float) -> tuple[float, list[list[int]]]:
    """
    Pack all children in stable order, balancing aspect against unused shelf space.

    The parent footprint is often tiny compared with its nested networks. Using its width as
    the wrapping limit made repeated compositions become taller at every reference level.
    """
    minimum = max(host_width, max(width for width, _ in boxes))
    area = sum(width * height for width, height in boxes) + host_width * host_height
    ideal = math.sqrt(area * 1.5)
    limits = {minimum, sum(width for width, _ in boxes) + _H_GAP * (len(boxes) - 1)}
    limits.update(max(minimum, ideal * factor) for factor in (0.75, 1.0, 1.25, 1.5, 2.0))
    choices = []
    for limit in sorted(limits):
        rows: list[list[int]] = [[]]
        used = 0.0
        for index, (width, _height) in enumerate(boxes):
            advance = width + (_H_GAP if rows[-1] else 0.0)
            if rows[-1] and used + advance > limit + 1e-9:
                rows.append([])
                used = 0.0
                advance = width
            rows[-1].append(index)
            used += advance
        width = max(host_width, max(sum(boxes[i][0] for i in row) + _H_GAP * (len(row) - 1) for row in rows))
        height = host_height + _CALLOUT_GAP + sum(max(boxes[i][1] for i in row) for row in rows) + _V_GAP * (len(rows) - 1)
        score = math.log(width / height / 1.5) ** 2 + 0.2 * (width * height / max(area, 1.0) - 1)
        choices.append((score, width, rows))
    _, width, rows = min(choices, key=lambda choice: (choice[0], choice[1]))
    return width, rows


def _attach_callouts(
    spec: RenderSpec,
    callouts: list[tuple[_Built, list[tuple[float, float]]]],
    host_width: float,
    host_height: float,
    depth: int,
) -> tuple[float, float, list[tuple[float, float]]]:
    """
    Pack expanded child boxes across the TOP of the host frame. Each parent footprint connects
    to a gold input anchor at the nested card's top-left. Returns the combined extent and each card's
    center in callout order.
    """
    if not callouts:
        return host_width, host_height, []
    boxes = [(child.spec.width + 2 * _PAD, child.spec.height + 2 * _PAD) for child, _ in callouts]
    available, rows = _callout_rows(boxes, host_width, host_height)

    # Center the host under the callout band so the nested strands hang symmetrically.
    host_shift = (available - host_width) / 2
    if host_shift > 0:
        _Built(spec=spec).translate(host_shift, 0.0)
        callouts = [(child, [(x + host_shift, y) for x, y in source_points]) for child, source_points in callouts]

    centers: list[tuple[float, float]] = [(0.0, 0.0)] * len(callouts)
    row_base = host_height + _CALLOUT_GAP
    for row in rows:
        row_height = max(boxes[i][1] for i in row)
        row_width = sum(boxes[i][0] for i in row) + _H_GAP * (len(row) - 1)
        x_cursor = (available - row_width) / 2  # center each row over the host
        for i in row:
            box_w, box_h = boxes[i]
            child, source_points = callouts[i]
            cx, cy = x_cursor + box_w / 2, row_base + box_h / 2
            centers[i] = (cx, cy)
            _place_child(spec, child, (cx, cy), depth)
            target_x, target_y = x_cursor + _NETWORK_ANCHOR_INSET, row_base + box_h - _NETWORK_ANCHOR_INSET
            spec.nodes.append(SpecNode(target_x, target_y, color=THEME["node_anchor"], size=0.65, role="network-input-anchor"))
            for source_x, source_y in source_points:
                spec.edges.append(SpecEdge(source_x, source_y, target_x, target_y, width=1.0, color=THEME["edge_callout"], alpha=0.55, role="nested-network"))
            x_cursor += box_w + _H_GAP
        row_base += row_height + _V_GAP

    return available, row_base - _V_GAP, centers


def _build_entry(
    entry: LibraryEntry,
    *,
    resolve: ResolveFn | None,
    budget: _Budget,
    depth: int,
    reference_depth: int,
    stack: tuple[str, ...],
    max_inline_depth: int,
) -> _Built:
    label = f"{entry.key}  L{entry.level}"
    if len(entry.payload["nodes"]) > budget.remaining:
        return _opaque_built(f"{label}\n{_entry_size_label(entry)}\ndetail exceeds render budget")
    if entry.entry_type == MODULE:
        built = _build_genome(
            genome_from_dict(entry.payload),
            resolve=resolve,
            budget=budget,
            depth=depth,
            reference_depth=reference_depth,
            stack=stack,
            max_inline_depth=max_inline_depth,
        )
        if "field_template" in entry.payload:
            version = entry.payload["field_template"].get("version", "unknown")
            label = f"{label}  repeated field H×W  {version}"
            built.spec.containers.append(SpecContainer(0.0, 0.0, built.spec.width, built.spec.height, label=label, depth=depth))
    elif entry.entry_type == COMPOSITION:
        built = _build_comp(
            comp_from_dict(entry.payload),
            resolve=resolve,
            budget=budget,
            depth=depth,
            reference_depth=reference_depth,
            stack=stack,
            max_inline_depth=max_inline_depth,
        )
    else:
        return _opaque_built(f"{label}  ?")
    built.label = label
    return built


def _build_ref(
    ref: str,
    *,
    resolve: ResolveFn | None,
    budget: _Budget,
    depth: int,
    reference_depth: int,
    stack: tuple[str, ...],
    max_inline_depth: int,
) -> _Built:
    if not ref.startswith("library:"):
        return _opaque_built(ref)  # live refs only exist mid-run; renders happen on admitted entries
    key = ref.removeprefix("library:")
    if key in stack or reference_depth >= max_inline_depth or resolve is None:
        return _opaque_built(key)
    entry = resolve(key)
    if entry is None:
        return _opaque_built(key)
    try:
        return _build_entry(
            entry,
            resolve=resolve,
            budget=budget,
            depth=depth + 1,
            reference_depth=reference_depth + 1,
            stack=(*stack, key),
            max_inline_depth=max_inline_depth,
        )
    except Exception:
        return _opaque_built(f"{entry.key}  L{entry.level}  ?")


def _edge_width(strength: float) -> float:
    return 0.3 + 0.8 * min(abs(strength), 3.0) / 3.0


def _layer_color(layer: int, max_layer: int) -> str:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import colors as mcolors

    palette = mcolors.LinearSegmentedColormap.from_list("versal", THEME["hidden_colors"])
    return str(mcolors.to_hex(palette(layer / max(max_layer, 1))))


def _build_genome(
    genome: Genome,
    *,
    resolve: ResolveFn | None,
    budget: _Budget,
    depth: int,
    reference_depth: int,
    stack: tuple[str, ...],
    max_inline_depth: int,
) -> _Built:
    spec = RenderSpec()
    if not genome.nodes:
        return _Built(spec=spec)

    # Layering: longest-path depth over forward + macro-implied edges. Cyclic genomes (crossover
    # artifacts) fall back to a pruned copy for LAYOUT only; edges still draw from the original.
    layout_genome = genome
    try:
        order = topological_order(layout_genome)
    except ValueError:
        layout_genome = make_acyclic(genome)
        order = topological_order(layout_genome)
    incoming: dict[int, list[int]] = {}
    for conn in layout_genome.forward_connections():
        incoming.setdefault(conn.out_id, []).append(conn.in_id)
    for source, target in macro_implied_edges(layout_genome):
        incoming.setdefault(target, []).append(source)
    layer: dict[int, int] = {}
    for node_id in order:
        predecessors = incoming.get(node_id, [])
        layer[node_id] = 0 if not predecessors else 1 + max(layer[pred] for pred in predecessors)

    stub_ids = genome.macro_output_ids

    degree: dict[int, int] = {node_id: 0 for node_id in genome.nodes}
    for conn in genome.enabled_connections():
        degree[conn.in_id] = degree.get(conn.in_id, 0) + 1
        degree[conn.out_id] = degree.get(conn.out_id, 0) + 1
    for source, target in macro_implied_edges(genome):
        degree[source] = degree.get(source, 0) + 1
        degree[target] = degree.get(target, 0) + 1

    kind_rank = {NodeKind.INPUT: 0, NodeKind.BIAS: 1, NodeKind.HIDDEN: 2, NodeKind.OUTPUT: 3}
    items = [_Item(key=node.id, layer=layer.get(node.id, 0), preds=incoming.get(node.id, []), sort_rank=(kind_rank[node.kind], node.id)) for node in genome.nodes.values()]
    positions, host_width, host_height = _place_items(items)
    budget.remaining -= len(genome.nodes)

    drawn_max_layer = max(layer.values(), default=1) or 1
    output_nodes: list[SpecNode] = []
    input_nodes: list[SpecNode] = []
    for node in genome.nodes.values():
        x, y = positions[node.id]
        node_degree = degree.get(node.id, 0)
        isolated = node_degree == 0
        if node.id in stub_ids:
            # A macro's footprint in the host: a purple hexagon distinct from hidden circles.
            color, marker, alpha, role = THEME["node_module"], "h", 1.0, "macro-footprint"
        elif node.kind is NodeKind.INPUT:
            color, marker, alpha, role = THEME["node_input"], "o", 1.0, "input"
        elif node.kind is NodeKind.BIAS:
            color, marker, alpha, role = THEME["node_bias"], "o", 0.7, "bias"
        elif node.kind is NodeKind.OUTPUT:
            color, marker, alpha, role = THEME["node_output"], "o", 1.0, "output"
        else:
            color, marker, alpha, role = _layer_color(layer.get(node.id, 0), drawn_max_layer), ("D" if node.aggregation == "product" else "o"), 1.0, "hidden"
        size = 0.5 if isolated else min(1.0 + 0.15 * node_degree, 2.5)
        drawn = SpecNode(x, y, color, size=size, marker=marker, alpha=0.25 if isolated else alpha, role="isolated" if isolated else role)
        spec.nodes.append(drawn)
        if node.kind is NodeKind.OUTPUT:
            output_nodes.append(drawn)
        elif node.kind is NodeKind.INPUT:
            input_nodes.append(drawn)

    for conn in genome.enabled_connections():
        source, target = positions.get(conn.in_id), positions.get(conn.out_id)
        if source is None or target is None:
            continue
        if conn.recurrent:
            spec.edges.append(
                SpecEdge(
                    source[0],
                    source[1],
                    target[0],
                    target[1],
                    width=_edge_width(conn.weight),
                    color=THEME["edge_recurrent"],
                    style="dashed",
                    curve=0.25,
                    alpha=0.6,
                    role="recurrent",
                    magnitude=abs(conn.weight),
                    signed_weight=conn.weight,
                )
            )
        else:
            spec.edges.append(
                SpecEdge(
                    source[0],
                    source[1],
                    target[0],
                    target[1],
                    width=_edge_width(conn.weight),
                    color=THEME["edge_positive"] if conn.weight >= 0.0 else THEME["edge_negative"],
                    alpha=0.42 if conn.weight >= 0.0 else 0.65,
                    role="forward-positive" if conn.weight >= 0.0 else "forward-negative",
                    magnitude=abs(conn.weight),
                    signed_weight=conn.weight,
                )
            )
    for source, target in macro_implied_edges(genome):
        source_pos, target_pos = positions.get(source), positions.get(target)
        if source_pos is None or target_pos is None:
            continue
        spec.edges.append(SpecEdge(source_pos[0], source_pos[1], target_pos[0], target_pos[1], width=1.0, color=THEME["edge_macro"], alpha=0.5, role="macro-implied"))

    callouts: list[tuple[_Built, list[tuple[float, float]]]] = []
    for macro in genome.macros:
        child = _build_ref(
            macro.ref,
            resolve=resolve,
            budget=budget,
            depth=depth,
            reference_depth=reference_depth,
            stack=stack,
            max_inline_depth=max_inline_depth,
        )
        anchors = [positions[stub_id] for stub_id in macro.output_node_ids if stub_id in positions]
        callouts.append((child, anchors))
    spec.width, spec.height, _centers = _attach_callouts(spec, callouts, host_width, host_height, depth + 1)
    from versal.spatial import SpatialGenome

    if isinstance(genome, SpatialGenome):
        assert genome.contract is not None
        copies = sum(max(0, high - low) for placement in genome.placements.values() for low, high in [placement.active(genome.contract)])
        definitions = len(genome.hidden_ids)
        spec.recipe_label = f"spatial · {definitions} definition{'s' if definitions != 1 else ''} · {copies:,} placements · cost {genome.complexity():,}"
    return _Built(spec=spec, output_nodes=output_nodes, input_nodes=input_nodes)


def _build_comp(
    comp: CompositionGenome,
    *,
    resolve: ResolveFn | None,
    budget: _Budget,
    depth: int,
    reference_depth: int,
    stack: tuple[str, ...],
    max_inline_depth: int,
) -> _Built:
    spec = RenderSpec()
    if not comp.nodes:
        return _Built(spec=spec)

    layer: dict[int, int] = {}
    incoming: dict[int, list[int]] = {}
    for edge in comp.enabled_edges():
        incoming.setdefault(edge.out_id, []).append(edge.in_id)
    try:
        for node_id in comp_topological_order(comp):
            predecessors = incoming.get(node_id, [])
            layer[node_id] = 0 if not predecessors else 1 + max(layer[pred] for pred in predecessors)
    except ValueError:
        layer = {node_id: 0 for node_id in comp.nodes}

    kind_rank = {CompNodeKind.INPUT: 0, CompNodeKind.MODULE: 1, CompNodeKind.OUTPUT: 2}
    items = [_Item(key=node.id, layer=layer.get(node.id, 0), preds=incoming.get(node.id, []), sort_rank=(kind_rank[node.kind], node.id)) for node in comp.nodes.values()]
    positions, host_width, host_height = _place_items(items)
    budget.remaining -= len(comp.nodes)

    output_nodes: list[SpecNode] = []
    input_nodes: list[SpecNode] = []
    for node in comp.nodes.values():
        x, y = positions[node.id]
        if node.kind is CompNodeKind.MODULE:
            color = THEME["node_module"]
            marker = "h"  # the module footprint remains distinct from ordinary round nodes
            size = 1.0 + math.log2(1 + max(node.in_width, node.out_width)) / 4
            role = "module-footprint"
        elif node.kind is CompNodeKind.INPUT:
            color = THEME["node_bias"] if node.ref == "__bias__" else THEME["node_input"]
            marker = "o"
            size = 1.0 + math.log2(1 + node.out_width) / 4
            role = "bias" if node.ref == "__bias__" else "input"
        else:
            color = THEME["node_output"]
            marker = "o"
            size = 1.0 + math.log2(1 + node.in_width) / 4
            role = "output"
        drawn = SpecNode(x, y, color, size=size, marker=marker, role=role)
        spec.nodes.append(drawn)
        if node.kind is CompNodeKind.OUTPUT:
            output_nodes.append(drawn)
        elif node.kind is CompNodeKind.INPUT and node.ref != "__bias__":
            input_nodes.append(drawn)

    # Glue is a width x width linear map, so each comp edge draws as ONE aggregate strand between
    # node centers, never a per-neuron fan-out.
    for edge in comp.enabled_edges():
        source, target = positions.get(edge.in_id), positions.get(edge.out_id)
        if source is None or target is None:
            continue
        strength = max((abs(value) for value in edge.glue), default=0.0)
        signed = sum(edge.glue)
        spec.edges.append(
            SpecEdge(
                source[0],
                source[1],
                target[0],
                target[1],
                width=_edge_width(strength),
                color=THEME["edge_positive"] if signed >= 0.0 else THEME["edge_negative"],
                alpha=0.55 if signed >= 0.0 else 0.65,
                role="composition-glue-positive" if signed >= 0.0 else "composition-glue-negative",
                magnitude=sum(abs(value) for value in edge.glue),
                signed_weight=signed,
            )
        )

    callouts: list[tuple[_Built, list[tuple[float, float]]]] = []
    for node in comp.nodes.values():
        if node.kind is CompNodeKind.MODULE:
            child = _build_ref(
                node.ref,
                resolve=resolve,
                budget=budget,
                depth=depth,
                reference_depth=reference_depth,
                stack=stack,
                max_inline_depth=max_inline_depth,
            )
            callouts.append((child, [positions[node.id]]))
    spec.width, spec.height, _centers = _attach_callouts(spec, callouts, host_width, host_height, depth + 1)
    return _Built(spec=spec, output_nodes=output_nodes, input_nodes=input_nodes)


# public builders


def build_genome_spec(
    genome: Genome,
    *,
    resolve: ResolveFn | None = None,
    node_budget: int = DEFAULT_NODE_BUDGET,
    max_inline_depth: int = DEFAULT_MAX_INLINE_DEPTH,
) -> RenderSpec:
    spec = _build_genome(
        genome,
        resolve=resolve,
        budget=_Budget(node_budget),
        depth=0,
        reference_depth=0,
        stack=(),
        max_inline_depth=max_inline_depth,
    ).spec
    spec.flow_label = "potential influence flow · weights/topology, not activations"
    return spec


def build_composition_spec(
    comp: CompositionGenome,
    *,
    resolve: ResolveFn | None = None,
    node_budget: int = DEFAULT_NODE_BUDGET,
    max_inline_depth: int = DEFAULT_MAX_INLINE_DEPTH,
) -> RenderSpec:
    spec = _build_comp(
        comp,
        resolve=resolve,
        budget=_Budget(node_budget),
        depth=0,
        reference_depth=0,
        stack=(),
        max_inline_depth=max_inline_depth,
    ).spec
    spec.flow_label = "potential influence flow · topology/glue, not activations"
    return spec


def build_entry_spec(
    entry: LibraryEntry,
    *,
    resolve: ResolveFn | None = None,
    node_budget: int = DEFAULT_NODE_BUDGET,
    max_inline_depth: int = DEFAULT_MAX_INLINE_DEPTH,
) -> RenderSpec:
    try:
        built = _build_entry(
            entry,
            resolve=resolve,
            budget=_Budget(node_budget),
            depth=0,
            reference_depth=0,
            stack=(entry.key,),
            max_inline_depth=max_inline_depth,
        )
        if built.opaque:
            built.spec.containers.append(SpecContainer(0.0, 0.0, built.spec.width, built.spec.height, label=built.label, depth=0, opaque=True))
        built.spec.flow_label = (
            "potential influence flow · weights/topology, not activations" if entry.entry_type == MODULE else "potential influence flow · topology/glue, not activations"
        )
        return built.spec
    except Exception:
        pass
    built = _opaque_built(f"{entry.key}  ?")
    built.spec.containers.append(SpecContainer(0.0, 0.0, built.spec.width, built.spec.height, label=built.label, depth=0, opaque=True))
    built.spec.flow_label = "potential influence flow · topology, not activations"
    return built.spec


# painting


def _edge_curve(edge: SpecEdge) -> float:
    """
    Use the same gentle bend at every drawing threshold.
    """
    if edge.curve or not edge.role.startswith(("forward", "composition-glue")):
        return edge.curve
    length = math.hypot(edge.x1 - edge.x0, edge.y1 - edge.y0)
    bend = min(0.07, 0.8 * _PAD / max(length, 1e-6))
    return -bend if (edge.signed_weight or 0.0) < 0 else bend


def _edge_points(edge: SpecEdge, pixels_per_unit: float = 1.0) -> list[tuple[float, float]]:
    """
    Approximate the shared quadratic curve to subpixel accuracy in the final image.
    """
    curve = _edge_curve(edge)
    if curve == 0.0:
        return [(edge.x0, edge.y0), (edge.x1, edge.y1)]
    dx, dy = edge.x1 - edge.x0, edge.y1 - edge.y0
    # Matplotlib arc3 uses this sign convention; the former density path mirrored its curves.
    control_x = (edge.x0 + edge.x1) / 2 + dy * curve
    control_y = (edge.y0 + edge.y1) / 2 - dx * curve
    steps = max(4, math.ceil(math.sqrt(math.hypot(dx, dy) * pixels_per_unit * abs(curve) / 0.4)))
    return [
        (
            (1 - t) ** 2 * edge.x0 + 2 * (1 - t) * t * control_x + t * t * edge.x1,
            (1 - t) ** 2 * edge.y0 + 2 * (1 - t) * t * control_y + t * t * edge.y1,
        )
        for index in range(steps + 1)
        for t in [index / steps]
    ]


def _edge_segments(edge: SpecEdge, pixels_per_unit: float = 1.0, points_to_pixels: float = 1.0) -> list[tuple[float, float, float, float]]:
    """
    Segment curves and physical dash lengths identically for batched and density drawing.
    """
    points = _edge_points(edge, pixels_per_unit)
    segments = [(x0, y0, x1, y1) for (x0, y0), (x1, y1) in zip(points, points[1:])]
    if edge.style != "dashed":
        return segments
    width = min(edge.width, 1.2) * points_to_pixels
    pattern = (max(3.7 * width, 2.0), max(1.6 * width, 1.5))
    phase, remaining = 0, pattern[0]
    dashed = []
    for x0, y0, x1, y1 in segments:
        length = math.hypot(x1 - x0, y1 - y0) * pixels_per_unit
        consumed = 0.0
        while consumed < length:
            step = min(remaining, length - consumed)
            start, end = consumed / length, (consumed + step) / length
            if phase == 0:
                dashed.append((x0 + (x1 - x0) * start, y0 + (y1 - y0) * start, x0 + (x1 - x0) * end, y0 + (y1 - y0) * end))
            consumed += step
            remaining -= step
            if remaining < 1e-9:
                phase = 1 - phase
                remaining = pattern[phase]
    return dashed


def _rasterized_spec_edges(
    spec: RenderSpec,
    *,
    pixel_width: int,
    pixel_height: int,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    points_to_pixels: float = 1.0,
) -> tuple[Any, int]:
    """
    Rasterize all edges at display resolution, using bounded antialiased working tiles.
    """
    from versal.rendering_raster import rasterized_edges

    return rasterized_edges(spec, pixel_width=pixel_width, pixel_height=pixel_height, x_range=x_range, y_range=y_range, points_to_pixels=points_to_pixels)


def _edge_drawing_scale(axis: Any) -> tuple[float, float]:
    """
    Return pixels per data unit and the stroke scale appropriate for this drawing area.
    """
    bounds = axis.get_window_extent()
    pixels_per_unit = min(bounds.width / max(abs(axis.get_xlim()[1] - axis.get_xlim()[0]), 1e-6), bounds.height / max(abs(axis.get_ylim()[1] - axis.get_ylim()[0]), 1e-6))
    points_per_unit = pixels_per_unit * 72 / axis.figure.dpi
    return pixels_per_unit, min(1.0, max(0.2, points_per_unit / 10.0))


def _draw_classic_edges(axis: Any, edges: list[SpecEdge], *, directional: bool, zorder: float = 2.2) -> None:
    """
    Draw fine strands with shared curvature, including scenes that need batched artists.
    """
    from matplotlib import colors as mcolors
    from matplotlib.collections import LineCollection
    from matplotlib.patches import FancyArrowPatch

    pixels_per_unit, stroke_scale = _edge_drawing_scale(axis)
    if directional:
        for edge in edges:
            axis.add_patch(
                FancyArrowPatch(
                    (edge.x0, edge.y0),
                    (edge.x1, edge.y1),
                    connectionstyle=f"arc3,rad={_edge_curve(edge)}",
                    color=mcolors.to_rgba(edge.color, edge.alpha),
                    linewidth=min(edge.width, 1.2) * stroke_scale,
                    linestyle=edge.style,
                    arrowstyle="-|>",
                    mutation_scale=3.0 * math.sqrt(stroke_scale),
                    shrinkA=2.0 * stroke_scale,
                    shrinkB=2.0 * stroke_scale,
                    capstyle="round",
                    joinstyle="round",
                    zorder=zorder,
                )
            )
        return

    # Collections retain the small-scene curves, without creating one artist per edge.
    for start in range(0, len(edges), 2048):
        paths, colors, widths = [], [], []
        for edge in edges[start : start + 2048]:
            if edge.style == "dashed":
                pieces = [[(x0, y0), (x1, y1)] for x0, y0, x1, y1 in _edge_segments(edge, pixels_per_unit, axis.figure.dpi / 72 * stroke_scale)]
            else:
                pieces = [_edge_points(edge, pixels_per_unit)]
            paths.extend(pieces)
            colors.extend([mcolors.to_rgba(edge.color, edge.alpha)] * len(pieces))
            widths.extend([min(edge.width, 1.2) * stroke_scale] * len(pieces))
        axis.add_collection(LineCollection(paths, colors=colors, linewidths=widths, capstyle="round", joinstyle="round", antialiased=True, zorder=zorder))


def _potential_flow_key(spec: RenderSpec) -> list[tuple[str, str]]:
    """
    Keep the portrait key limited to the connection roles present in this network.
    """
    if not spec.flow_label or not spec.flow_label.startswith("potential influence flow"):
        return []
    roles = {edge.role for edge in spec.edges}
    entries: list[tuple[str, str]] = []
    if "forward-positive" in roles or "composition-glue-positive" in roles:
        entries.append((THEME["edge_positive"], "positive"))
    if "forward-negative" in roles or "composition-glue-negative" in roles:
        entries.append((THEME["edge_negative"], "negative"))
    if "recurrent" in roles:
        entries.append((THEME["edge_recurrent"], "recurrent"))
    if "macro-implied" in roles:
        entries.append((THEME["edge_macro"], "macro"))
    if "nested-network" in roles:
        entries.append((THEME["edge_callout"], "nested"))
    return entries


def _draw_potential_flow_legend(axis: Any, spec: RenderSpec) -> None:
    """
    Place a compact key below the drawing instead of over the network's bottom rail.
    """
    from matplotlib.lines import Line2D

    entries = _potential_flow_key(spec)
    if entries:
        handles = [Line2D([], [], color=color, linewidth=0.9, label=label) for color, label in entries]
        axis.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=min(3, len(entries)), frameon=False, fontsize=6, labelcolor=THEME["label"])


def _points_per_unit(axis: Any, spec: RenderSpec, x_padding: float) -> float:
    """
    Measure the actual drawing area, including subplot and equal-aspect constraints.
    """
    bounds = axis.get_window_extent()
    pixels = min(bounds.width / max(spec.width + 2 * x_padding, 1e-6), bounds.height / max(spec.height + 2 * _PAD, 1e-6))
    return pixels * 72 / axis.figure.dpi


def draw_spec(axis: Any, spec: RenderSpec, *, title: str | None = None, x_padding: float = _PAD, show_footer: bool = True) -> None:
    """
    Paint a dark network portrait with fine connections and bounded, softly rounded markers.
    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import colors as mcolors
    from matplotlib.patches import FancyBboxPatch

    from versal.utils.logging import Logger

    axis.set_facecolor(THEME["background"])
    x_range = (-x_padding, spec.width + x_padding)
    y_range = (-_PAD, spec.height + _PAD)
    axis.set_xlim(*x_range)
    axis.set_ylim(*y_range)
    axis.set_aspect("equal")
    axis.apply_aspect()
    points_per_unit = _points_per_unit(axis, spec, x_padding)
    for box in sorted(spec.containers, key=lambda item: item.depth):
        fill = THEME["panel_opaque"] if box.opaque else (THEME["panel_even"] if box.depth % 2 == 0 else THEME["panel_odd"])
        axis.add_patch(
            FancyBboxPatch(
                (box.x0, box.y0),
                box.x1 - box.x0,
                box.y1 - box.y0,
                boxstyle="round,pad=0,rounding_size=0.3",
                facecolor=fill,
                edgecolor=box.accent or THEME["container_edge"],
                linewidth=0.7 if box.accent else 0.45,
                alpha=box.alpha,
                zorder=1,
            )
        )
        if box.label and box.depth <= 1:
            # Expert names and usage stay visible; repeated nested IDs and renderer diagnostics
            # would drown out the network at overview scale. Keep full labels in the semantic spec.
            label_size = min(7.0, max(2.5, points_per_unit * 0.42))
            parts = box.label.splitlines()[0].split("  ")
            annotations = [part for part in parts if part.endswith("%)") or part in {"stone", "retired", "route evicted"}]
            annotation = " · ".join(annotations)
            name = "  ".join(part for part in parts if part not in annotations)
            available_points = max((box.x1 - box.x0 - 0.3) * points_per_unit, 1.0)
            available = max(6, int(available_points / (label_size * 0.55)))
            name = name if len(name) <= available else name[: available - 1] + "…"
            annotation_size = min(label_size, available_points / max(len(annotation) * 0.6, 1.0))
            offset = annotation_size * 1.3 / max(points_per_unit, 1e-6) if annotation else 0.0
            axis.text(box.x0 + 0.15, box.y1 + 0.08 + offset, name, fontsize=label_size, color=THEME["label"], ha="left", va="bottom", zorder=4)
            if annotation:
                axis.text(box.x0 + 0.15, box.y1 + 0.08, annotation, fontsize=annotation_size, color=THEME["node_anchor"], fontweight="bold", ha="left", va="bottom", zorder=4)

    for text in spec.texts:
        size = min(text.size, max(2.0, points_per_unit * 0.55))
        axis.text(text.x, text.y, text.text, fontsize=size, color=text.color, ha=text.ha, va=text.va, alpha=text.alpha, zorder=4)

    # Raster pixels match the actual axes, including equal-aspect and heading/legend margins.
    # Working-memory bounds belong to tiles, not to the displayed resolution.
    bounds = axis.get_window_extent()
    pixel_width = max(2, math.ceil(bounds.width))
    pixel_height = max(2, math.ceil(bounds.height))
    _, stroke_scale = _edge_drawing_scale(axis)
    points_to_pixels = axis.figure.dpi / 72 * stroke_scale
    feed_edges = [edge for edge in spec.edges if edge.role in _FEED_EDGE_ROLES]
    routing_edges = [edge for edge in spec.edges if edge.role in _ROUTING_EDGE_ROLES]
    legend_edges = [edge for edge in spec.edges if edge.role == "legend"]
    solution_edges = [edge for edge in spec.edges if edge.role.startswith("solution-")]
    network_edges = [edge for edge in spec.edges if edge.role not in _FEED_EDGE_ROLES | _ROUTING_EDGE_ROLES and edge.role != "legend" and not edge.role.startswith("solution-")]
    rendered_edges = 0
    straight_count = sum(edge.curve == 0.0 for edge in network_edges)
    curved_count = len(network_edges) - straight_count
    rasterize_feeds = len(feed_edges) > _EXPLICIT_EDGE_LIMIT
    rasterize_network = len(network_edges) > _EXPLICIT_EDGE_LIMIT and (straight_count > _MAX_STRAIGHT_EDGES or curved_count > _MAX_CURVED_EDGES)
    try:
        feed_image = None
        rasterized_feeds = 0
        if rasterize_feeds:
            feed_image, rasterized_feeds = _rasterized_spec_edges(
                RenderSpec(edges=feed_edges),
                pixel_width=pixel_width,
                pixel_height=pixel_height,
                x_range=x_range,
                y_range=y_range,
                points_to_pixels=points_to_pixels,
            )
        edge_image = None
        rasterized_edges = 0
        if rasterize_network:
            raster_spec = RenderSpec(edges=network_edges)
            edge_image, rasterized_edges = _rasterized_spec_edges(
                raster_spec,
                pixel_width=pixel_width,
                pixel_height=pixel_height,
                x_range=x_range,
                y_range=y_range,
                points_to_pixels=points_to_pixels,
            )

        if feed_image is not None:
            axis.imshow(feed_image, extent=(*x_range, *y_range), origin="upper", interpolation="none", aspect="equal", zorder=1.8)
            rendered_edges += rasterized_feeds
        elif feed_edges:
            _draw_classic_edges(axis, feed_edges, directional=len(feed_edges) <= _EXPLICIT_EDGE_LIMIT, zorder=1.8)
            rendered_edges += len(feed_edges)

        if len(network_edges) <= _EXPLICIT_EDGE_LIMIT:
            _draw_classic_edges(axis, network_edges, directional=True, zorder=2.2)
            rendered_edges += len(network_edges)
        elif not rasterize_network:
            _draw_classic_edges(axis, network_edges, directional=False, zorder=2.2)
            rendered_edges += len(network_edges)
        elif edge_image is not None:
            axis.imshow(edge_image, extent=(*x_range, *y_range), origin="upper", interpolation="none", aspect="equal", zorder=2)
            rendered_edges += rasterized_edges

        if routing_edges:
            _draw_classic_edges(axis, routing_edges, directional=len(routing_edges) <= _EXPLICIT_EDGE_LIMIT, zorder=2.4)
            rendered_edges += len(routing_edges)
        if legend_edges:
            _draw_classic_edges(axis, legend_edges, directional=True, zorder=3.2)
            rendered_edges += len(legend_edges)

    except Exception as error:
        Logger.get_logger().warning("hybrid Datashader edge layer failed: %s: %s", type(error).__name__, error)
        fallback_edges = feed_edges + network_edges + routing_edges + legend_edges
        rendered_edges = min(len(fallback_edges), _CLASSIC_FALLBACK_EDGE_LIMIT)
        _draw_classic_edges(axis, fallback_edges[:rendered_edges], directional=len(fallback_edges) <= _EXPLICIT_EDGE_LIMIT)

    if solution_edges:
        from versal.rendering_solution_layout import draw_solution_edges

        draw_solution_edges(axis, solution_edges)
        rendered_edges += len(solution_edges)

    Logger.get_logger().debug("portrait includes %d of %d scene edges", rendered_edges, len(spec.edges))

    # Scatter sizes are square points. Use the actual axes, not the full figure, and cap the
    # final area after emphasis. At overview scale, allow fine dots rather than a large minimum.
    # These antialiased markers also replace the redundant, formerly enlarged node raster.
    diameter = min(max(0.14 * points_per_unit, 0.65), 6.0)
    for marker in sorted({node.marker for node in spec.nodes}):
        group_nodes = [node for node in spec.nodes if node.marker == marker]
        rgba_nodes = [mcolors.to_rgba(node.color, node.alpha) for node in group_nodes]
        axis.scatter(
            [node.x for node in group_nodes],
            [node.y for node in group_nodes],
            s=[min(diameter**2 * node.size, 36.0) for node in group_nodes],
            c=rgba_nodes,
            marker=marker,
            linewidths=0.0,
            antialiased=True,
            zorder=3,
        )

    if show_footer and spec.flow_label:
        _draw_potential_flow_legend(axis, spec)

    axis.set_xlim(*x_range)
    axis.set_ylim(*y_range)
    axis.set_aspect("equal")
    axis.axis("off")
    if title is not None:
        axis.set_title(title, fontsize=9, color=THEME["title"])


def _render_figure_size(spec: RenderSpec, dpi: int) -> tuple[float, float]:
    """Aspect-aware figure inches with a hard final-canvas memory bound."""
    # Aspect-preserving sizing: clipping each side independently used to hand a tall-narrow spec a
    # square figure, and set_aspect("equal") filled the rest with dead background.
    scale = min(1.0, 30.0 / (0.6 * max(spec.width, spec.height, 1e-6)))
    fig_w = max(spec.width * 0.6 * scale, 4.0)
    fig_h = max(spec.height * 0.6 * scale, 4.0)
    pixel_count = fig_w * fig_h * dpi * dpi
    if pixel_count > _MAX_RENDER_PIXELS:
        pixel_scale = math.sqrt(_MAX_RENDER_PIXELS / pixel_count)
        fig_w *= pixel_scale
        fig_h *= pixel_scale
    return fig_w, fig_h


def _render_spec_png(out_path: Path, spec: RenderSpec, title: str, *, dpi: int = _RENDER_DPI, x_padding: float = _PAD) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig_w, fig_h = _render_figure_size(spec, dpi)
    temporary = _temporary_sibling(out_path)
    figure, axis = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    try:
        figure.patch.set_facecolor(THEME["background"])
        # Reserve physical space before measuring marker size. The heading/key belong to the
        # canvas, so equal-aspect padding cannot collapse them onto the network or one another.
        heading = textwrap.fill(title, width=max(24, int(fig_w * 72 / 4.8)))
        if spec.recipe_label:
            heading += "\n" + textwrap.fill(spec.recipe_label, width=max(24, int(fig_w * 72 / 4.8)))
        key = _potential_flow_key(spec)
        key_columns = min(len(key), 3 if fig_w < 6 else 5) or 1
        key_rows = math.ceil(len(key) / key_columns)
        top_inches = 0.24 + 0.16 * len(heading.splitlines())
        bottom_inches = 0.22 + 0.16 * key_rows
        figure.subplots_adjust(left=0.04, right=0.96, bottom=bottom_inches / fig_h, top=1 - top_inches / fig_h)
        figure.suptitle(heading, y=1 - 0.12 / fig_h, fontsize=9, color=THEME["title"], va="top")
        draw_spec(axis, spec, x_padding=x_padding, show_footer=False)
        if key:
            handles = [Line2D([], [], color=color, linewidth=0.9, label=label) for color, label in key]
            figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.08 / fig_h), ncol=key_columns, frameon=False, fontsize=6, labelcolor=THEME["label"])
        figure.savefig(temporary, dpi=dpi, facecolor=figure.get_facecolor())
        temporary.replace(out_path)
    finally:
        plt.close(figure)
        temporary.unlink(missing_ok=True)
    return out_path


# large individual module portraits


def _accumulate_density_lines(canvas: Any, frame: Any, datashader: Any, numpy: Any, current: Any | None, *, line_width: float = 1.0) -> Any:
    """
    Accumulate antialiased strokes; shared by native tiles and standalone density portraits.
    """
    aggregate = canvas.line(frame, x=["x0", "x1"], y=["y0", "y1"], axis=1, agg=datashader.sum("weight"), line_width=line_width)
    values = numpy.nan_to_num(numpy.asarray(aggregate.data), nan=0.0).astype("float32", copy=False)
    if current is None:
        return aggregate.copy(data=values)
    current.data += values
    return current


def _render_large_module_density(out_path: Path, entry: LibraryEntry) -> _LargeRenderMetadata:
    from versal.rendering_density import _render_large_module_density as render_density

    return render_density(out_path, entry)


def _temporary_sibling(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{out_path.stem}-", suffix=".tmp.png", dir=out_path.parent)
    os.close(descriptor)
    return Path(name)


def _render_large_module_png(out_path: Path, entry: LibraryEntry) -> _LargeRenderMetadata:
    temporary = _temporary_sibling(out_path)
    try:
        metadata = _render_large_module_density(temporary, entry)
        temporary.replace(out_path)
        return metadata
    except Exception as error:
        temporary.unlink(missing_ok=True)
        from versal.utils.logging import Logger

        reason = f"{type(error).__name__}: {error}"
        Logger.get_logger().warning("large module density render failed for %s: %s", entry.key, reason)
        fallback = _temporary_sibling(out_path)
        try:
            spec = build_entry_spec(entry, node_budget=0)
            _render_spec_png(fallback, spec, f"{entry.key}  L{entry.level} {entry.entry_type}\nDatashader portrait unavailable: {reason}")
            fallback.replace(out_path)
        finally:
            fallback.unlink(missing_ok=True)
        connections = entry.payload.get("connections", [])
        enabled_count = sum(bool(connection.get("enabled", False)) for connection in connections) if isinstance(connections, list) else 0
        return _LargeRenderMetadata(
            node_count=len(entry.payload.get("nodes", [])),
            enabled_edge_count=enabled_count,
            isolated_input_count=0,
            rendered_edge_count=0,
            semantic_layout_mode="opaque-fallback",
            fallback_reason=reason,
        )


def render_network(
    directory: Path,
    genome: Genome,
    *,
    title: str,
    library: ModuleLibrary | None = None,
    max_inline_depth: int = DEFAULT_MAX_INLINE_DEPTH,
) -> Path:
    """Render a flat genome (macros expand into callouts when a library is supplied) to `net.png`."""
    resolve = library_resolver(library) if library is not None else None
    return _render_spec_png(directory / "net.png", build_genome_spec(genome, resolve=resolve, max_inline_depth=max_inline_depth), title)


def render_composition_network(
    directory: Path,
    comp: CompositionGenome,
    *,
    title: str,
    library: ModuleLibrary | None = None,
    max_inline_depth: int = DEFAULT_MAX_INLINE_DEPTH,
) -> Path:
    """Render a composition (module refs expand into callouts when a library is supplied) to `net.png`."""
    resolve = library_resolver(library) if library is not None else None
    return _render_spec_png(directory / "net.png", build_composition_spec(comp, resolve=resolve, max_inline_depth=max_inline_depth), title)


def render_entry(
    out_path: Path,
    entry: LibraryEntry,
    *,
    library: ModuleLibrary | None = None,
    node_budget: int = DEFAULT_NODE_BUDGET,
    max_inline_depth: int = DEFAULT_MAX_INLINE_DEPTH,
) -> Path:
    if entry.entry_type == MODULE and len(entry.payload.get("nodes", [])) > node_budget:
        _render_large_module_png(out_path, entry)
        return out_path
    resolve = library_resolver(library) if library is not None else None
    spec = build_entry_spec(entry, resolve=resolve, node_budget=node_budget, max_inline_depth=max_inline_depth)
    return _render_spec_png(out_path, spec, f"{entry.key}  L{entry.level} {entry.entry_type}")


# gallery


def _cell_title(summary: dict[str, Any]) -> str:
    inputs = "+".join(str(item["width"]) for item in summary["io"]["inputs"])
    label = f"{summary['key']}  L{summary['level']} {summary['entry_type'][0]}  {inputs}->{summary['io']['output']['width']}  m={summary.get('accepted_metric', 0.0):.2f}"
    return f"{label}  retired" if summary.get("retired", False) else label


def render_library_gallery(
    library: ModuleLibrary,
    out_path: Path,
    *,
    columns: int = 4,
    include_retired: bool = False,
    include_dependencies: bool = True,
    max_inline_depth: int = DEFAULT_MAX_INLINE_DEPTH,
) -> Path:
    """One contact-sheet PNG of every (selected) library entry, drawn through the same spec/draw
    pipeline as the single renders. One bad entry must never kill the sheet."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = library.summaries(include_retired=include_retired, include_dependencies=include_dependencies)
    resolve = library_resolver(library)

    if not rows:
        figure, axis = plt.subplots(figsize=(6, 4))
        figure.patch.set_facecolor(THEME["background"])
        axis.set_facecolor(THEME["background"])
        axis.text(0.5, 0.5, "library is empty", ha="center", va="center", color=THEME["label"])
        axis.axis("off")
    else:
        columns = max(1, min(columns, len(rows)))
        grid_rows = math.ceil(len(rows) / columns)
        cell_w, cell_h = 4.2, 3.2
        scale = min(1.0, 60.0 / (grid_rows * cell_h))
        figure, axes = plt.subplots(grid_rows, columns, figsize=(columns * cell_w * scale, grid_rows * cell_h * scale), squeeze=False)
        figure.patch.set_facecolor(THEME["background"])
        flat_axes = [axis for row_axes in axes for axis in row_axes]
        for axis, summary in zip(flat_axes, rows):
            try:
                # A contact sheet is an index, not the full recursive portrait: one reference level
                # preserves each entry's architecture without reducing deep compositions to slivers.
                spec = build_entry_spec(
                    library.load(summary["key"]),
                    resolve=resolve,
                    node_budget=GALLERY_NODE_BUDGET,
                    max_inline_depth=min(max_inline_depth, 1),
                )
                draw_spec(axis, spec, show_footer=False)
            except Exception:
                axis.set_facecolor(THEME["background"])
                axis.text(0.5, 0.5, f"{summary['key']}\nrender failed", ha="center", va="center", color=THEME["label"], fontsize=7)
                axis.axis("off")
            axis.set_title(_cell_title(summary), fontsize=7, color=THEME["title"])
        for axis in flat_axes[len(rows) :]:
            axis.set_facecolor(THEME["background"])
            axis.axis("off")

    temporary = _temporary_sibling(out_path)
    try:
        figure.tight_layout()
        figure.savefig(temporary, dpi=150, facecolor=figure.get_facecolor())
        temporary.replace(out_path)
    finally:
        plt.close(figure)
        temporary.unlink(missing_ok=True)
    return out_path


# motif atlas

# Hidden-node tints for the atlas only: a tanh-gated motif should read at a glance without text.
# Identity stays neutral so the interesting activations pop.
_ACTIVATION_TINTS = {"identity": "#8b93b5", "tanh": "#7dcfff", "relu": "#9ece6a", "sigmoid": "#bb9af7", "sin": "#e0af68", "gaussian": "#f7768e"}


def build_motif_spec(node_labels: tuple[NodeLabel, ...], edges: tuple[tuple[int, int, int], ...]) -> RenderSpec:
    """One canonical motif as a tiny labeled digraph, in the shared visual vocabulary. Layered by
    longest path over forward+macro edges; recurrent edges are time-delayed so they never layer."""
    spec = RenderSpec()
    size = len(node_labels)
    if size == 0:
        return spec
    forward = [(source, target) for source, target, mask in edges if mask & (FORWARD_EDGE | MACRO_EDGE) and source != target]
    layer = {index: 0 for index in range(size)}
    for _ in range(size):
        changed = False
        for source, target in forward:
            if layer[target] < layer[source] + 1:
                layer[target] = layer[source] + 1
                changed = True
        if not changed:
            break
    else:
        layer = {index: index for index in range(size)}  # a forward cycle cannot layer; index order will do

    items = [_Item(key=index, layer=layer[index], preds=[source for source, target in forward if target == index], sort_rank=(0, index)) for index in range(size)]
    positions, spec.width, spec.height = _place_items(items)

    for index, (kind, second, aggregation, stub) in enumerate(node_labels):
        x, y = positions[index]
        if stub or kind == "module":
            color, marker, role = THEME["node_module"], "h", "module-footprint"
        elif kind == "input":
            color, marker, role = (THEME["node_bias"] if second == "bias" else THEME["node_input"]), "o", "bias" if second == "bias" else "input"
        elif kind == "bias":
            color, marker, role = THEME["node_bias"], "o", "bias"
        elif kind == "output":
            color, marker, role = THEME["node_output"], "o", "output"
        else:
            color, marker, role = _ACTIVATION_TINTS.get(second, THEME["edge_forward"]), ("D" if aggregation == "product" else "o"), "hidden"
        spec.nodes.append(SpecNode(x, y, color, size=1.3, marker=marker, role=role))

    for source, target, mask in edges:
        if source == target:
            # A recurrent self-loop (the TRM refinement motif) draws as a small arc riding the node:
            # arc3 renders nothing when both endpoints coincide.
            x, y = positions[source]
            spec.edges.append(
                SpecEdge(
                    x - 0.2,
                    y + 0.18,
                    x + 0.2,
                    y + 0.18,
                    width=1.2,
                    color=THEME["edge_recurrent"],
                    style="dashed",
                    curve=1.6,
                    alpha=0.8,
                    role="recurrent",
                )
            )
            continue
        (x0, y0), (x1, y1) = positions[source], positions[target]
        if mask & FORWARD_EDGE:
            spec.edges.append(SpecEdge(x0, y0, x1, y1, width=1.4, color=THEME["edge_positive"], alpha=0.7, role="forward-positive"))
        if mask & MACRO_EDGE:
            spec.edges.append(SpecEdge(x0, y0, x1, y1, width=1.2, color=THEME["edge_macro"], alpha=0.6, role="macro-implied"))
        if mask & RECURRENT_EDGE:
            spec.edges.append(SpecEdge(x0, y0, x1, y1, width=1.2, color=THEME["edge_recurrent"], style="dashed", curve=0.25, alpha=0.7, role="recurrent"))
    return spec


def render_motif_atlas(out_path: Path, motifs: list[MotifRecord], *, columns: int = 6, empty_note: str | None = None) -> Path:
    """A contact sheet of recurring motifs (per-cell axes, like the library gallery: the single-spec
    figure floor makes merged grids awkward). One bad motif must never kill the sheet. `empty_note`
    prints beneath the empty-state headline so a reader knows WHY the atlas is bare (small library,
    min_support too high), rather than assuming the search found nothing."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not motifs:
        figure, axis = plt.subplots(figsize=(6, 4))
        figure.patch.set_facecolor(THEME["background"])
        axis.set_facecolor(THEME["background"])
        axis.text(0.5, 0.6, "no recurring motifs yet", ha="center", va="center", color=THEME["label"])
        if empty_note:
            wrapped_note = "\n".join(textwrap.wrap(empty_note, width=64))
            axis.text(0.5, 0.32, wrapped_note, ha="center", va="center", color=THEME["label"], fontsize=7)
        axis.axis("off")
    else:
        columns = max(1, min(columns, len(motifs)))
        grid_rows = math.ceil(len(motifs) / columns)
        figure, axes = plt.subplots(grid_rows, columns, figsize=(columns * 2.6, grid_rows * 2.4), squeeze=False)
        figure.patch.set_facecolor(THEME["background"])
        flat_axes = [axis for row_axes in axes for axis in row_axes]
        for axis, record in zip(flat_axes, motifs):
            try:
                draw_spec(axis, build_motif_spec(record.graph.node_labels, record.graph.edges), show_footer=False)
            except Exception:
                axis.set_facecolor(THEME["background"])
                axis.text(0.5, 0.5, f"{record.fingerprint}\nrender failed", ha="center", va="center", color=THEME["label"], fontsize=7)
                axis.axis("off")
            axis.set_title(f"{record.diversity_class}  s={record.support} n={record.occurrences}", fontsize=7, color=THEME["title"])
        for axis in flat_axes[len(motifs) :]:
            axis.set_facecolor(THEME["background"])
            axis.axis("off")

    temporary = _temporary_sibling(out_path)
    try:
        figure.tight_layout()
        figure.savefig(temporary, dpi=150, facecolor=figure.get_facecolor())
        temporary.replace(out_path)
    finally:
        plt.close(figure)
        temporary.unlink(missing_ok=True)
    return out_path


# overmind: the whole routed model in one frame


@dataclass(slots=True)
class OvermindVertex:
    """
    Read-only routed-expert data used by the renderer.
    """

    key: str
    label: str
    retired: bool = False
    usage: float = 0.0
    entry_share: float = 0.0
    exit_share: float = 0.0
    mean_step: float | None = None
    embedding_rank: int = 0
    stepping_stone: bool = False
    solution_only: bool = False


def overmind_vertex_label(key: str, *, usage: float | None = None, stepping_stone: bool = False, retired: bool = False, route_evicted: bool = False) -> str:
    """
    Keep expert annotations identical in live and saved-metadata portraits.
    """
    label = key + (f"  ({usage:.0%})" if usage is not None else "")
    if stepping_stone:
        label += "  stone"
    if retired:
        label += "  retired"
    elif route_evicted:
        label += "  route evicted"
    return label


@dataclass(slots=True)
class OvermindView:
    """
    Plain routed-model and saved-solution data required for an overmind render.
    """

    vertices: list[OvermindVertex]
    input_signatures: list[str]
    output_signatures: list[str]
    d_model: int
    top_k: int
    max_steps: int
    pathways: list[tuple[int, int, float]] = field(default_factory=list)
    traffic_observed: bool = True
    solution_paths: tuple[SolutionPath, ...] = ()


def prune_overmind_view(view: OvermindView) -> OvermindView:
    from versal.rendering_overmind import prune_overmind_view as prune

    return prune(view)


_OVERMIND_COLUMNS = 8
_OVERMIND_DPI = 300
_OVERMIND_X_PADDING = 2 * _PAD


def build_overmind_spec(
    view: OvermindView,
    *,
    resolve: ResolveFn | None = None,
    node_budget: int = DEFAULT_NODE_BUDGET,
    cell_node_budget: int = 160,
    columns: int = _OVERMIND_COLUMNS,
    legend: bool = True,
    legend_mode: str = "full",
    max_inline_depth: int = DEFAULT_MAX_INLINE_DEPTH,
) -> RenderSpec:
    from versal.rendering_overmind import build_overmind_spec as build

    return build(
        view,
        resolve=resolve,
        node_budget=node_budget,
        cell_node_budget=cell_node_budget,
        columns=columns,
        legend=legend,
        legend_mode=legend_mode,
        max_inline_depth=max_inline_depth,
    )


def render_overmind(
    out_path: Path,
    view: OvermindView,
    *,
    library: ModuleLibrary | None = None,
    node_budget: int = DEFAULT_NODE_BUDGET,
    max_inline_depth: int = DEFAULT_MAX_INLINE_DEPTH,
) -> Path:
    """
    Render full and current-only portraits of the routed model, plus focused solution paths.

    Writing ``overmind.png`` also writes ``overmind_pruned.png``.  The full portrait retains
    retired experts as opaque historical cards; the pruned portrait removes them and compacts the
    survivors into the same eight-column grid.
    """
    from versal.rendering_solutions import render_focused_paths, with_solution_cards

    resolve = library_resolver(library) if library is not None else None
    view = with_solution_cards(view)
    spec = build_overmind_spec(view, resolve=resolve, node_budget=node_budget, legend_mode="adaptive", max_inline_depth=max_inline_depth)
    live = sum(1 for vertex in view.vertices if not vertex.retired and not vertex.solution_only)
    total = sum(not vertex.solution_only for vertex in view.vertices)
    title = f"overmind · {live} current / {total} total"
    rendered = _render_spec_png(out_path, spec, title, dpi=_OVERMIND_DPI, x_padding=_OVERMIND_X_PADDING)

    if not out_path.stem.endswith("_pruned"):
        pruned_path = out_path.with_name(f"{out_path.stem}_pruned{out_path.suffix}")
        pruned = prune_overmind_view(view)
        pruned_spec = build_overmind_spec(pruned, resolve=resolve, node_budget=node_budget, legend_mode="adaptive", max_inline_depth=max_inline_depth)
        pruned_title = f"overmind · {sum(not vertex.solution_only for vertex in pruned.vertices)} current experts"
        _render_spec_png(pruned_path, pruned_spec, pruned_title, dpi=_OVERMIND_DPI, x_padding=_OVERMIND_X_PADDING)
    if view.solution_paths:
        render_focused_paths(out_path.parent / "paths", view, resolve=resolve, max_inline_depth=max_inline_depth)
    return rendered

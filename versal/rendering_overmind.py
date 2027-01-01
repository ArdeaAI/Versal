"""
Routed overmind layout and pruning.
"""

import math
from typing import Any

from versal.library import LibraryEntry
from versal.reference_depth import DEFAULT_MAX_INLINE_DEPTH
from versal.rendering import (
    _EXPLICIT_EDGE_LIMIT,
    _H_GAP,
    _NETWORK_ANCHOR_INSET,
    _PAD,
    DEFAULT_NODE_BUDGET,
    THEME,
    OvermindView,
    RenderSpec,
    ResolveFn,
    SpecContainer,
    SpecEdge,
    SpecNode,
    SpecText,
    _Budget,
    _build_entry,
    _Built,
    _edge_width,
    _entry_size_label,
    _layer_color,
    _opaque_built,
    _place_child,
)

_ROW_GAP = 2.4
_BAND_GAP = 4
_BAND_H = 1.6
_LEGEND_COLUMNS = 2
_LEGEND_ROW_STEP = 1.45
_LEGEND_WIDTH = 18.0
_OVERMIND_COLUMNS = 8
_FEED_GUTTER = 3.2


def _bundled_feeds(
    spec: RenderSpec,
    view: OvermindView,
    children: list[_Built],
    rows: list[list[int]],
    rails: list[tuple[float, float]],
    anchors: list[tuple[float, float]],
    bottoms: list[tuple[float, float]],
    inputs: list[tuple[float, float]],
    outputs: list[tuple[float, float]],
    *,
    grid_left: float,
    grid_width: float,
    uniform: bool,
) -> None:
    """
    Show the shared router bus once, with local branches for every participating expert.

    The ledgers contain per-expert gate mass, not adapter-to-expert attribution. Shared trunks
    express that same connectivity without repeating an all-to-all fan across every card.
    """
    left, right = grid_left - _FEED_GUTTER * 0.65, grid_left + grid_width + _FEED_GUTTER * 0.65
    entry_rails, exit_rails = [], []

    def strand(source: tuple[float, float], target: tuple[float, float], role: str, share: float | None = None, *, curve: float = 0.0) -> None:
        weight = max(share, 0.05) if share is not None else 1.0
        width = (0.8 if uniform else _edge_width(weight * 3)) if share is not None else 0.65
        length = math.hypot(target[0] - source[0], target[1] - source[1])
        curve = math.copysign(min(abs(curve), 0.6 / max(length, 1e-6)), curve)
        spec.edges.append(
            SpecEdge(
                *source,
                *target,
                width=width,
                color=THEME["edge_entry" if role == "routing-entry" else "edge_exit"],
                alpha=0.38 if share is not None else 0.24,
                curve=curve,
                role=role,
                magnitude=weight,
            )
        )

    for row, (entry_y, exit_y) in zip(rows, rails):
        entry_indices = [i for i in row if not view.vertices[i].retired and not view.vertices[i].solution_only and (uniform or view.vertices[i].entry_share > 0)]
        exit_indices = [i for i in row if not view.vertices[i].retired and not view.vertices[i].solution_only and (uniform or view.vertices[i].exit_share > 0)]
        if entry_indices:
            entry_rails.append(entry_y)
            strand((left, entry_y), (max(anchors[i][0] for i in entry_indices), entry_y), "routing-entry")
            for i in entry_indices:
                strand((anchors[i][0], entry_y), anchors[i], "routing-entry", view.vertices[i].entry_share, curve=0.12)
        if exit_indices:
            exit_rails.append(exit_y)
            sources = [(i, [(node.x, node.y) for node in children[i].output_nodes] or [bottoms[i]]) for i in exit_indices]
            strand((min(x for _i, points in sources for x, _y in points), exit_y), (right, exit_y), "routing-exit")
            for i, points in sources:
                for source in points:
                    strand(source, (source[0], exit_y), "routing-exit", view.vertices[i].exit_share, curve=-0.04)

    if entry_rails:
        top = inputs[0][1] - 2.0
        strand((max(x for x, _y in inputs), top), (left, top), "routing-entry")
        for source in inputs:
            strand(source, (source[0], top), "routing-entry", curve=0.12)
        strand((left, top), (left, min(entry_rails)), "routing-entry")
    if exit_rails:
        bottom = outputs[0][1] + 2.0
        strand((right, max(exit_rails)), (right, bottom), "routing-exit")
        strand((right, bottom), (min(x for x, _y in outputs), bottom), "routing-exit")
        for target in outputs:
            strand((target[0], bottom), target, "routing-exit", curve=-0.12)


def prune_overmind_view(view: OvermindView) -> OvermindView:
    """
    Remove retired cards and compact the remaining portrait without changing its grid width.

    Vertex order is preserved, so :func:`build_overmind_spec` repacks the survivors left-to-right
    into the same eight-column rows.  Pathway indices are remapped and edges touching a hidden
    vertex disappear.
    """

    kept = [index for index, vertex in enumerate(view.vertices) if not vertex.retired]
    remap = {old: new for new, old in enumerate(kept)}
    pathways = [(remap[source], remap[target], weight) for source, target, weight in view.pathways if source in remap and target in remap]
    return OvermindView(
        vertices=[view.vertices[index] for index in kept],
        input_signatures=list(view.input_signatures),
        output_signatures=list(view.output_signatures),
        d_model=view.d_model,
        top_k=view.top_k,
        max_steps=view.max_steps,
        pathways=pathways,
        traffic_observed=view.traffic_observed,
        solution_paths=view.solution_paths,
    )


def _overmind_legend_entries(*, traffic_observed: bool = True) -> list[tuple[str, dict[str, Any], str]]:
    """Every marker/edge class the overmind canvas can show, as (swatch kind, params, label) rows."""
    early, deep = _layer_color(0, 3), _layer_color(3, 3)
    return [
        ("node", {"color": THEME["node_input"], "marker": "o"}, "input"),
        ("node", {"color": THEME["node_bias"], "marker": "o", "alpha": 0.7}, "bias"),
        ("node", {"color": THEME["node_output"], "marker": "o"}, "output"),
        ("node", {"color": early, "marker": "o"}, "hidden · early"),
        ("node", {"color": deep, "marker": "o"}, "hidden · deep"),
        ("node", {"color": deep, "marker": "D"}, "product gate"),
        ("node", {"color": THEME["node_module"], "marker": "h"}, "module"),
        ("node", {"color": THEME["node_anchor"], "marker": "o", "size": 0.65}, "nested input"),
        ("node", {"color": deep, "marker": "o", "alpha": 0.25, "size": 0.5}, "unused"),
        ("box", {}, "collapsed / retired"),
        ("edge", {"color": THEME["edge_forward"]}, "positive"),
        ("edge", {"color": THEME["edge_negative"]}, "negative"),
        ("edge", {"color": THEME["edge_recurrent"], "style": "dashed", "curve": 0.25}, "recurrent"),
        ("edge", {"color": THEME["edge_macro"]}, "macro"),
        ("edge", {"color": THEME["edge_glue"]}, "composition"),
        ("edge", {"color": THEME["edge_callout"]}, "nested"),
        (
            "edge",
            {"color": THEME["edge_pathway"], "curve": 0.25},
            "routing · observed" if traffic_observed else "routing · potential",
        ),
        ("edge", {"color": THEME["edge_entry"], "alpha": 0.6}, "input feed"),
        ("edge", {"color": THEME["edge_exit"], "alpha": 0.6}, "output feed"),
    ]


def _adaptive_overmind_legend_entries(
    children: list[_Built],
    view: OvermindView,
    *,
    traffic_observed: bool,
) -> list[tuple[str, dict[str, Any], str]]:
    """Return only legend rows represented by the focused current-only portrait."""
    nodes = [node for child in children for node in child.spec.nodes]
    edges = [edge for child in children for edge in child.spec.edges]
    node_roles = {node.role for node in nodes}
    edge_roles = {edge.role for edge in edges}
    hidden_colors = {node.color for node in nodes if node.role == "hidden"}
    labels = {"input", "output"}
    if "bias" in node_roles:
        labels.add("bias")
    if hidden_colors:
        labels.add("hidden · early")
    if len(hidden_colors) > 1:
        labels.add("hidden · deep")
    if any(node.marker == "D" for node in nodes):
        labels.add("product gate")
    if node_roles & {"macro-footprint", "module-footprint"}:
        labels.add("module")
    if view.vertices:
        labels.add("nested input")
        labels.update({"input feed", "output feed"})
    if "isolated" in node_roles:
        labels.add("unused")
    if any(child.opaque for child in children):
        labels.add("collapsed / retired")
    if edge_roles & {"forward", "forward-positive", "composition-glue-positive"}:
        labels.add("positive")
    if edge_roles & {"forward-negative", "composition-glue-negative"}:
        labels.add("negative")
    if "recurrent" in edge_roles:
        labels.add("recurrent")
    if "macro-implied" in edge_roles:
        labels.add("macro")
    if any(role.startswith("composition-glue") for role in edge_roles):
        labels.add("composition")
    if "nested-network" in edge_roles:
        labels.add("nested")
    if view.pathways:
        labels.add("routing · observed" if traffic_observed else "routing · potential")
    return [entry for entry in _overmind_legend_entries(traffic_observed=traffic_observed) if entry[2] in labels]


def _overmind_legend(spec: RenderSpec, x0: float, y_top: float, entries: list[tuple[str, dict[str, Any], str]]) -> float:
    """Append a compact two-column key panel at the right margin; returns its width."""
    spec.texts.append(SpecText(x0 + 0.6, y_top - 0.6, "key", size=8.0, color=THEME["title"]))
    item_width = _LEGEND_WIDTH / _LEGEND_COLUMNS
    for index, (kind, params, label) in enumerate(entries):
        column, row = divmod(index, math.ceil(len(entries) / _LEGEND_COLUMNS))
        item_x = x0 + column * item_width
        y = y_top - 1.4 - row * _LEGEND_ROW_STEP
        if kind == "node":
            spec.nodes.append(SpecNode(item_x + 1.0, y, color=params["color"], size=params.get("size", 1.2), marker=params.get("marker", "o"), alpha=params.get("alpha", 1.0)))
        elif kind == "edge":
            spec.edges.append(
                SpecEdge(
                    item_x + 0.4,
                    y,
                    item_x + 1.8,
                    y,
                    width=0.7,
                    color=params["color"],
                    style=params.get("style", "solid"),
                    curve=params.get("curve", 0.0),
                    alpha=params.get("alpha", 0.9),
                    role="legend",
                )
            )
        else:
            spec.containers.append(SpecContainer(item_x + 0.3, y - 0.35, item_x + 1.9, y + 0.35, label="", depth=1, opaque=True))
        spec.texts.append(SpecText(item_x + 2.4, y, label, size=5.7))
    rows = math.ceil(len(entries) / _LEGEND_COLUMNS)
    bottom = y_top - 1.4 - max(rows - 1, 0) * _LEGEND_ROW_STEP - 0.8
    spec.containers.append(SpecContainer(x0, bottom, x0 + _LEGEND_WIDTH, y_top, label="", depth=0))
    return _LEGEND_WIDTH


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
    focus: bool = False,
) -> RenderSpec:
    """
    Build a top-down adapter, expert-grid, and output-head portrait.

    ``cell_node_budget`` prevents one large expert from distorting the entire grid.
    """
    from versal.rendering_solution_layout import add_solution_traces
    from versal.rendering_solutions import with_solution_cards

    view = with_solution_cards(view)
    spec = RenderSpec()
    selected = {path.key for path in view.solution_paths}
    inputs = view.input_signatures or ["(no input adapter yet)"]
    outputs = view.output_signatures or ["(no output head yet)"]
    columns = max(1, columns)

    budget = _Budget(node_budget)
    children: list[_Built] = []
    for vertex in view.vertices:
        entry: LibraryEntry | None = None
        if vertex.key:
            allowance = min(cell_node_budget, budget.remaining)
            if focus and vertex.key not in selected:
                allowance = min(allowance, 8)
            cell_budget = _Budget(allowance)
            entry = resolve(vertex.key) if resolve is not None else None
            try:
                # An overmind cell is a root payload, just like render_entry: selecting it for the
                # grid does not consume a reference level. Seed its key only for cycle detection.
                child = (
                    _build_entry(
                        entry,
                        resolve=resolve,
                        budget=cell_budget,
                        depth=1,
                        reference_depth=0,
                        stack=(vertex.key,),
                        max_inline_depth=max_inline_depth,
                    )
                    if entry is not None
                    else _opaque_built(vertex.key)
                )
            except Exception:
                child = _opaque_built(f"{vertex.key}  ?")
            budget.remaining -= allowance - cell_budget.remaining
        else:
            child = _opaque_built(vertex.label)
        child.label = f"{vertex.label}\n{_entry_size_label(entry)}" if child.opaque and entry is not None else vertex.label
        child.opaque = child.opaque or vertex.retired  # retired experts read as opaque footprints
        children.append(child)
    boxes = [(child.spec.width + 2 * _PAD, child.spec.height + 2 * _PAD) for child in children]
    live = [index for index, vertex in enumerate(view.vertices) if not vertex.retired and not vertex.solution_only]
    uniform = all(view.vertices[index].entry_share <= 0.0 and view.vertices[index].exit_share <= 0.0 for index in live)
    feed_count = sum(
        (len(inputs) if uniform or view.vertices[i].entry_share > 0 else 0)
        + (len(outputs) * max(1, len(children[i].output_nodes)) if uniform or view.vertices[i].exit_share > 0 else 0)
        for i in live
    )
    bundle_feeds = feed_count > _EXPLICIT_EDGE_LIMIT
    trace_count = len(view.solution_paths)
    gutter = (_FEED_GUTTER if bundle_feeds or trace_count else 0.0) + trace_count * 0.55
    max_tags = max([sum(signature in path.inputs or signature == path.output for path in view.solution_paths) for signature in [*inputs, *outputs]], default=0)
    band_gap = _BAND_GAP + trace_count * 0.2 + max_tags * 1.2
    row_gap = _ROW_GAP + (min(trace_count, columns * 2) * 0.45 if trace_count else 0.0)

    # Rows of `columns` in arrival (traffic) order; WITHIN a row, latent order keeps similar experts
    # adjacent on the x axis. Rows are independently centered flow rows, never rigid column slots:
    # one oversized cell would otherwise blow a whole column wide and smear the rest.
    rows = [list(range(start, min(start + columns, len(children)))) for start in range(0, len(children), columns)]
    for row in rows:
        row.sort(key=lambda index: (view.vertices[index].embedding_rank, index))
    row_heights = [max(boxes[i][1] for i in row) for row in rows]
    row_widths = [sum(boxes[i][0] for i in row) + _H_GAP * (len(row) - 1) for row in rows]
    grid_width = max([*row_widths, 8.0])
    content_width = grid_width + 2 * gutter
    grid_height = sum(row_heights) + row_gap * max(len(rows) - 1, 0)

    legend_entries = (
        _adaptive_overmind_legend_entries(children, view, traffic_observed=view.traffic_observed)
        if legend and legend_mode == "adaptive"
        else (_overmind_legend_entries(traffic_observed=view.traffic_observed) if legend else [])
    )
    legend_height = 2.2 + _LEGEND_ROW_STEP * math.ceil(len(legend_entries) / _LEGEND_COLUMNS)
    core_height = 2 * (_BAND_H + band_gap) + grid_height
    legend_below = bool(legend_entries) and legend_mode == "adaptive" and content_width < _LEGEND_WIDTH
    content_y_shift = legend_height + _ROW_GAP if legend_below else 0.0
    content_x_shift = gutter + ((_LEGEND_WIDTH - content_width) / 2 if legend_below else 0.0)
    total_height = core_height + content_y_shift if legend_below else max(core_height, legend_height)

    bottoms: list[tuple[float, float]] = [(0.0, 0.0)] * len(children)
    anchors: list[tuple[float, float]] = [(0.0, 0.0)] * len(children)
    content_top = content_y_shift + core_height
    rails: list[tuple[float, float]] = []
    y_cursor = content_top - _BAND_H - band_gap  # y-up frame: the top rail of the first row
    card_boxes: list[SpecContainer] = []
    for row, row_height, row_width in zip(rows, row_heights, row_widths):
        rails.append((y_cursor + _ROW_GAP * 0.68, y_cursor - row_height - _ROW_GAP * 0.45))
        x_cursor = content_x_shift + (grid_width - row_width) / 2
        for i in row:
            box_w, box_h = boxes[i]
            cx, cy = x_cursor + box_w / 2, y_cursor - box_h / 2  # top-aligned: a clean rail for input feeds
            _place_child(spec, children[i], (cx, cy), depth=1)
            card_boxes.append(spec.containers[-1])
            if focus and view.vertices[i].key not in selected:
                for node in children[i].spec.nodes:
                    node.alpha *= 0.18
                for edge in children[i].spec.edges:
                    edge.alpha *= 0.18
                for text in children[i].spec.texts:
                    text.alpha *= 0.18
                spec.containers[-1].alpha = 0.3
            bottoms[i] = (cx, y_cursor - box_h)
            anchors[i] = (cx - box_w / 2 + _NETWORK_ANCHOR_INSET, y_cursor - _NETWORK_ANCHOR_INSET)
            spec.nodes.append(SpecNode(*anchors[i], color=THEME["node_anchor"], size=0.65, role="network-input-anchor"))
            if not children[i].opaque and box_w < 2.5:
                # draw_spec skips container labels on narrow boxes; every cell still deserves a name
                spec.texts.append(SpecText(cx - box_w / 2 + 0.15, y_cursor + 0.08, children[i].label, size=5.0, va="bottom"))
            x_cursor += box_w + _H_GAP
        y_cursor -= row_height + row_gap

    def _band(signatures: list[str], y: float, color: str) -> list[tuple[float, float]]:
        placed: list[tuple[float, float]] = []
        for index, signature in enumerate(signatures):
            x = content_x_shift + grid_width * (index + 1) / (len(signatures) + 1)
            spec.nodes.append(SpecNode(x, y, color=color, size=1.4, marker="o", role="input-adapter" if color == THEME["node_input"] else "output-head"))
            spec.texts.append(SpecText(x, y - 0.45, signature, size=6.0, ha="center", va="top"))
            placed.append((x, y))
        return placed

    input_positions = _band(inputs, content_top - 0.5, THEME["node_input"])
    output_positions = _band(outputs, content_y_shift + 0.5, THEME["node_output"])

    def _outputs(index: int) -> list[tuple[float, float]]:
        rendered = children[index].output_nodes
        return [(node.x, node.y) for node in rendered] if rendered else [bottoms[index]]

    if bundle_feeds:
        _bundled_feeds(spec, view, children, rows, rails, anchors, bottoms, input_positions, output_positions, grid_left=content_x_shift, grid_width=grid_width, uniform=uniform)

    # Small scenes retain explicit feeds; crowded scenes express the same shared connectivity
    # through gutters. Neither presentation invents per-adapter traffic attribution.
    for index in [] if bundle_feeds else live:
        vertex = view.vertices[index]
        entry_width = 0.8 if uniform else (_edge_width(vertex.entry_share * 3) if vertex.entry_share > 0.0 else 0.0)
        exit_width = 0.8 if uniform else (_edge_width(vertex.exit_share * 3) if vertex.exit_share > 0.0 else 0.0)
        alpha = 0.6
        if entry_width > 0.0:
            for x, y in input_positions:
                spec.edges.append(
                    SpecEdge(
                        x,
                        y,
                        anchors[index][0],
                        anchors[index][1],
                        width=entry_width,
                        color=THEME["edge_entry"],
                        alpha=alpha,
                        role="routing-entry",
                        magnitude=max(vertex.entry_share, 0.05),
                    )
                )
        if exit_width > 0.0:
            for source_x, source_y in _outputs(index):
                for x, y in output_positions:
                    spec.edges.append(
                        SpecEdge(
                            source_x,
                            source_y,
                            x,
                            y,
                            width=exit_width,
                            color=THEME["edge_exit"],
                            alpha=alpha,
                            role="routing-exit",
                            magnitude=max(vertex.exit_share, 0.05),
                        )
                    )

    # Pathways connect expert outputs to target anchors; self-transitions loop to the same card.
    for source, target, weight in view.pathways:
        if not (0 <= source < len(children) and 0 <= target < len(children)):
            continue
        if view.vertices[source].retired or view.vertices[target].retired or view.vertices[source].solution_only or view.vertices[target].solution_only:
            continue
        x1, y1 = anchors[target]
        for x0, y0 in _outputs(source):
            spec.edges.append(
                SpecEdge(
                    x0,
                    y0,
                    x1,
                    y1,
                    width=_edge_width(weight * 3),
                    color=THEME["edge_pathway"],
                    curve=0.25,
                    alpha=0.25 + 0.6 * min(weight, 1.0),
                    role="routing-observed" if view.traffic_observed else "routing-potential",
                    magnitude=weight,
                )
            )

    spec.width = max(content_width, _LEGEND_WIDTH) if legend_below else content_width
    if legend_below:
        _overmind_legend(spec, 0.0, legend_height - 0.4, legend_entries)
    elif legend:
        spec.width = content_width + 2 * _H_GAP + _overmind_legend(spec, content_width + 2 * _H_GAP, total_height - 0.5, legend_entries)
    spec.height = total_height
    spec.flow_label = (
        "observed routing flow · gate-mass traffic, not activation analysis"
        if view.traffic_observed
        else "routing potential · cold structural view, not observed traffic or activations"
    )
    if trace_count:
        # Slot order differs from vertex order after latent sorting within a row.
        boxes_by_index = {i: box for i, box in zip((i for row in rows for i in row), card_boxes)}
        for edge in spec.edges:
            if edge.role.startswith("routing-"):
                edge.alpha *= 0.2 if focus else 0.5
        add_solution_traces(
            spec,
            view,
            children,
            boxes_by_index,
            rows,
            input_positions,
            output_positions,
            grid_left=content_x_shift,
            grid_width=grid_width,
            content_top=content_top,
            content_bottom=content_y_shift,
        )
        spec.flow_label = "saved solution wiring · labeled by task; faint routing edges show pooled traffic, not solution scores"
    return spec

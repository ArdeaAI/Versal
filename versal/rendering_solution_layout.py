"""
Continuous, labeled saved-solution wiring above the overmind's background topology.
"""

import math
import textwrap
from typing import Any

from versal.rendering import THEME, OvermindView, RenderSpec, SpecContainer, SpecEdge, SpecText, _Built


def add_solution_traces(
    spec: RenderSpec,
    view: OvermindView,
    children: list[_Built],
    boxes: dict[int, SpecContainer],
    rows: list[list[int]],
    inputs: list[tuple[float, float]],
    outputs: list[tuple[float, float]],
    *,
    grid_left: float,
    grid_width: float,
    content_top: float,
    content_bottom: float,
) -> None:
    """
    Give each task a separate lane and labeled junctions; preserve all internal edge semantics.
    """
    by_key = {vertex.key: i for i, vertex in enumerate(view.vertices) if not vertex.retired}
    input_positions = dict(zip(view.input_signatures, inputs))
    output_positions = dict(zip(view.output_signatures, outputs))
    row_of = {index: number for number, row in enumerate(rows) for index in row}
    row_slots: dict[int, int] = {}
    for positions, is_input in ((input_positions, True), (output_positions, False)):
        for signature, (x, y) in positions.items():
            tagged = [path for path in view.solution_paths if signature in path.inputs] if is_input else [path for path in view.solution_paths if signature == path.output]
            for tag, path in enumerate(tagged):
                offset = 1.5 + tag * 1.2
                spec.texts.append(SpecText(x + 0.3, y - offset if is_input else y + offset, path.path_id, size=6.0, color=path.color))
    max_tags = max([sum(signature in path.inputs or signature == path.output for path in view.solution_paths) for signature in [*input_positions, *output_positions]], default=0)
    panel_x = spec.width + 2.0
    panel_y = spec.height - 1.0
    spec.texts.append(SpecText(panel_x + 0.5, panel_y, "saved solution paths", size=8.0, color=THEME["title"], va="top"))
    spec.texts.append(
        SpecText(
            panel_x + 0.5,
            panel_y - 2.0,
            "solid: accepted · dashed: best unaccepted attempt\nscores belong to saved networks\nfaint routing edges show pooled traffic\ninternal colors keep their meaning",
            size=6.0,
            va="top",
        )
    )
    panel_y -= 9.0
    for lane, path in enumerate(view.solution_paths):
        label = "\n".join(textwrap.fill(line, 53) for line in path.caption.splitlines())
        spec.texts.append(SpecText(panel_x + 0.5, panel_y, label, size=6.0, color=path.color, va="top"))
        pair = " + ".join(path.inputs) + " → " + path.output
        pair_label = textwrap.fill(pair, 53)
        spec.texts.append(SpecText(panel_x + 0.5, panel_y - label.count("\n") - 2.0, pair_label, size=5.8, va="top"))
        panel_y -= 6.0 + label.count("\n") + pair_label.count("\n")
        index = by_key.get(path.key)
        if index is None:
            continue
        box, child = boxes[index], children[index]
        box.accent = path.color
        slot = row_slots.get(row_of[index], 0)
        row_slots[row_of[index]] = slot + 1
        entry_y = max(boxes[i].y1 for i in rows[row_of[index]]) + 1.6 + slot * 0.4
        exit_y = min(boxes[i].y0 for i in rows[row_of[index]]) - 0.5 - slot * 0.4
        left = grid_left - 2.0 - lane * 0.55
        right = grid_left + grid_width + 2.0 + lane * 0.55
        top = content_top - 2.2 - max_tags * 1.2 - lane * 0.2
        bottom = content_bottom + 2.2 + max_tags * 1.2 + lane * 0.2
        entry = (box.x0 + 0.4, box.y1 - 0.4)
        exit_point = (box.x1 - 0.4, box.y0 + 0.4)

        def chain(points: list[tuple[float, float]], *, role: str = "solution-trace", alpha: float = 0.9) -> None:
            for start, end in zip(points, points[1:]):
                if start == end:
                    continue
                spec.edges.append(SpecEdge(*start, *end, width=0.8, color=path.color, alpha=alpha, style="solid" if path.accepted else "dashed", role=role, path_id=path.path_id))

        # A missing executable has an identified footprint, never a fabricated through-path.
        if not path.unavailable:
            for signature in path.inputs:
                if signature in input_positions:
                    source = input_positions[signature]
                    chain([source, (source[0], top), (left, top), (left, entry_y), (entry[0], entry_y), entry])
            # The branches reach concrete outer ports, not similarly colored nested inputs.
            for node in child.input_nodes:
                chain([entry, (node.x, node.y)], role="solution-port", alpha=0.6)
            for node in child.output_nodes:
                chain([(node.x, node.y), (box.x1 - 0.4, node.y), exit_point], role="solution-port", alpha=0.6)
            if path.output in output_positions:
                target = output_positions[path.output]
                chain([exit_point, (exit_point[0], exit_y), (right, exit_y), (right, bottom), (target[0], bottom), target])
        for x, y in (entry, exit_point):
            spec.texts.append(SpecText(x + 0.3, y - 0.5, path.path_id, size=6.0, color=path.color, va="top"))
    spec.width = panel_x + 58.0
    if panel_y < 0:
        # Small or empty scenes still need room for all task captions.
        shift = -panel_y + 1.0
        _Built(spec).translate(0, shift)
        spec.height += shift


def draw_solution_edges(axis: Any, edges: list[SpecEdge]) -> None:
    """
    Keep traced paths crisp and directional above dense layers, even at large scene counts.
    """
    from matplotlib.collections import LineCollection
    from matplotlib.patches import FancyArrowPatch

    from versal.rendering import _edge_drawing_scale

    _pixels, scale = _edge_drawing_scale(axis)
    scale = max(scale, 0.45)
    for edge in edges:
        # A fine dark separation keeps same-color crossings and dense backgrounds readable.
        axis.add_collection(LineCollection([[(edge.x0, edge.y0), (edge.x1, edge.y1)]], colors=[THEME["background"]], linewidths=2.0 * scale, alpha=0.85, zorder=3.3))
        axis.add_patch(
            FancyArrowPatch(
                (edge.x0, edge.y0),
                (edge.x1, edge.y1),
                connectionstyle="arc3,rad=0",
                color=edge.color,
                alpha=edge.alpha,
                linewidth=edge.width * scale,
                linestyle=edge.style,
                arrowstyle="-|>" if edge.role == "solution-trace" else "-",
                mutation_scale=4.0 * math.sqrt(scale),
                shrinkA=0,
                shrinkB=0,
                capstyle="round",
                joinstyle="round",
                zorder=3.4,
            )
        )

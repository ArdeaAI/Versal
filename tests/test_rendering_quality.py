"""
Large portraits retain fine geometry, complete networks, and consistent semantic colors.
"""

import copy
import math
from collections import Counter
from colorsys import rgb_to_hsv
from typing import Any

import numpy as np
import pytest
from matplotlib import colors

from versal import rendering
from versal.evolution.composition import CompEdgeGene, CompNodeGene, CompNodeKind, CompositionGenome, comp_to_dict
from versal.evolution.genome import ConnectionGene, Genome, NodeGene, NodeKind, genome_to_dict
from versal.library import COMPOSITION, MODULE, LibraryEntry
from versal.rendering import THEME, OvermindVertex, OvermindView, RenderSpec, SpecEdge


def _nested_entries() -> dict[str, LibraryEntry]:
    """
    A complete repeated composition tree, independent of the user's experiment library.
    """
    leaf = Genome(
        nodes={0: NodeGene(0, NodeKind.INPUT, "identity"), 1: NodeGene(1, NodeKind.HIDDEN, "sin"), 2: NodeGene(2, NodeKind.OUTPUT, "identity")},
        connections=[ConnectionGene(0, 1, -1.0, True, 0), ConnectionGene(1, 2, 1.0, True, 1)],
    )
    entries = {"leaf": LibraryEntry(key="leaf", entry_type=MODULE, level=1, io={}, payload=genome_to_dict(leaf), weights_frozen=True, provenance={})}
    previous = "leaf"
    for level in range(3):
        nodes = {0: CompNodeGene(0, CompNodeKind.INPUT, "IN", 0, 1), 1: CompNodeGene(1, CompNodeKind.OUTPUT, "OUT", 1, 0)}
        edges = []
        for branch in range(2, 6):
            nodes[branch] = CompNodeGene(branch, CompNodeKind.MODULE, f"library:{previous}", 1, 1)
            edges.extend([CompEdgeGene(0, branch, True, branch * 2, (1.0,)), CompEdgeGene(branch, 1, True, branch * 2 + 1, (-0.5,))])
        key = f"level{level}"
        entries[key] = LibraryEntry(
            key=key, entry_type=COMPOSITION, level=level + 2, io={}, payload=comp_to_dict(CompositionGenome(nodes, edges)), weights_frozen=True, provenance={}
        )
        previous = key
    return entries


def test_nested_packing_preserves_complete_tree_without_tall_stacks() -> None:
    entries = _nested_entries()
    saved = copy.deepcopy(entries)
    spec = rendering.build_entry_spec(entries["level2"], resolve=entries.get)
    # Three four-way composition levels: 64 leaves, 21 composition shells, 84 callout anchors.
    assert spec.node_count == 64 * 3 + 21 * 6 + 84
    assert len(spec.edges) == 64 * 2 + 21 * 8 + 84
    assert len(spec.containers) == 84
    assert not any(box.opaque for box in spec.containers)
    assert max(spec.width, spec.height) / min(spec.width, spec.height) < 2
    assert entries == saved
    for node in spec.nodes:
        assert 0 <= node.x <= spec.width and 0 <= node.y <= spec.height


@pytest.mark.parametrize("historical_count", [0, 130])
def test_large_overmind_keeps_experts_and_routes_while_bundling_only_feeds(historical_count: int) -> None:
    entries = _nested_entries()
    vertices = [OvermindVertex("level1", f"expert{i}  (1%)  stone", embedding_rank=i, entry_share=0.1, exit_share=0.2) for i in range(70)]
    vertices += [OvermindVertex("leaf", f"retired{i}", retired=True, embedding_rank=70 + i) for i in range(historical_count)]
    view = OvermindView(vertices, [f"IN{i}" for i in range(19)], [f"OUT{i}" for i in range(18)], 8, 2, 4, [(i, (i + 1) % 70, 0.5) for i in range(70)])
    spec = rendering.build_overmind_spec(view, resolve=entries.get, legend=False)
    roots = [box for box in spec.containers if box.depth == 1]
    assert len(roots) == len(vertices)
    assert all(f"expert{i}  (1%)  stone" in {box.label.splitlines()[0] for box in roots} for i in range(70))
    assert len({round(box.y1, 8) for box in roots}) == math.ceil(len(vertices) / 8)
    # After the detail budget is spent, compact footprints can make this fixture wider than tall.
    assert max(spec.width, spec.height) / min(spec.width, spec.height) < 4
    assert Counter(edge.role for edge in spec.edges)["routing-observed"] == 70

    entry = [edge for edge in spec.edges if edge.role == "routing-entry"]
    exit_ = [edge for edge in spec.edges if edge.role == "routing-exit"]
    assert len(entry) + len(exit_) < 70 * 5  # independent of the adapter/expert Cartesian product
    fed = {(edge.x1, edge.y1) for edge in entry}
    for box in roots[:70]:
        assert any(x == pytest.approx(box.x0 + 0.3) and y == pytest.approx(box.y1 - 0.3) for x, y in fed)
    for box in roots[70:]:
        assert not any(x == pytest.approx(box.x0 + 0.3) and y == pytest.approx(box.y1 - 0.3) for x, y in fed)

    # Repacking and bundling do not remove any network nodes or internal edges.
    small_feeds = copy.deepcopy(view)
    small_feeds.input_signatures, small_feeds.output_signatures = ["IN"], ["OUT"]
    unbundled = rendering.build_overmind_spec(small_feeds, resolve=entries.get, legend=False)

    def internal(value: RenderSpec) -> Counter:
        return Counter((edge.role, edge.color, edge.signed_weight) for edge in value.edges if not edge.role.startswith("routing-"))

    assert internal(spec) == internal(unbundled)
    assert spec.node_count - 37 == unbundled.node_count - 2


def test_bundled_feeds_respect_zero_traffic_and_cold_views() -> None:
    vertices = [OvermindVertex("", f"v{i}", embedding_rank=i, entry_share=0.5, exit_share=0.5) for i in range(25)]
    vertices[-1].entry_share = vertices[-1].exit_share = 0
    view = OvermindView(vertices, [f"IN{i}" for i in range(19)], [f"OUT{i}" for i in range(18)], 8, 2, 4)
    for cold in (False, True):
        if cold:
            for vertex in vertices:
                vertex.entry_share = vertex.exit_share = 0
            view.traffic_observed = False
        spec = rendering.build_overmind_spec(view, legend=False)
        last = next(box for box in spec.containers if box.label == "v24")
        input_feed = [edge for edge in spec.edges if edge.role == "routing-entry"]
        receives = any((edge.x1, edge.y1) == pytest.approx((last.x0 + 0.3, last.y1 - 0.3)) for edge in input_feed)
        assert receives == cold
        assert ("routing potential" in str(spec.flow_label)) == cold
        # Adapter rails flow toward the input trunk and away from the output trunk.
        top_rail = max((edge for edge in input_feed if edge.y0 == edge.y1), key=lambda edge: edge.y0)
        assert top_rail.x0 > top_rail.x1
        output_feed = [edge for edge in spec.edges if edge.role == "routing-exit"]
        bottom_rail = min((edge for edge in output_feed if edge.y0 == edge.y1), key=lambda edge: edge.y0)
        assert bottom_rail.x0 > bottom_rail.x1


def test_tiled_edges_are_antialiased_and_invariant_to_tile_and_chunk_boundaries(monkeypatch) -> None:
    edges = [
        SpecEdge(-0.4, 0.1, 1.4, 0.9, 0.7, THEME["edge_positive"], role="forward-positive"),
        SpecEdge(0.1, -0.3, 0.8, 1.2, 1.1, THEME["edge_negative"], role="forward-negative", signed_weight=-1),
        SpecEdge(0.05, 0.95, 0.95, 0.1, 0.8, THEME["edge_macro"], curve=-0.4),
        SpecEdge(0.05, 0.2, 0.95, 0.9, 0.8, THEME["edge_recurrent"], curve=0.3, style="dashed"),
        SpecEdge(0.31, 0.0, 0.31, 1.0, 1.0, THEME["edge_callout"]),
    ]
    kwargs: dict[str, Any] = dict(pixel_width=193, pixel_height=257, x_range=(0.0, 1.0), y_range=(0.0, 1.0), points_to_pixels=2.0)
    single, included = rendering._rasterized_spec_edges(RenderSpec(edges=edges), **kwargs)
    monkeypatch.setattr(rendering, "_HYBRID_MAX_RASTER_DIMENSION", 48)
    monkeypatch.setattr(rendering, "_HYBRID_MAX_RASTER_PIXELS", 48 * 48)
    monkeypatch.setattr(rendering, "_DENSITY_EDGE_CHUNK", 3)
    tiled, tiled_included = rendering._rasterized_spec_edges(RenderSpec(edges=edges), **kwargs)
    assert included == tiled_included == len(edges)
    assert single.shape == tiled.shape == (257, 193, 4)
    np.testing.assert_allclose(tiled, single, atol=1)
    assert len(np.unique(single[:, :, 3])) > 25  # coverage is fractional, not blocky binary pixels


def test_dense_layer_uses_axes_pixels_even_above_tile_limit(monkeypatch) -> None:
    import matplotlib.pyplot as plt

    captured = []

    def raster(spec, **kwargs):
        captured.append(kwargs)
        return np.zeros((kwargs["pixel_height"], kwargs["pixel_width"], 4), dtype=np.uint8), len(spec.edges)

    monkeypatch.setattr(rendering, "_rasterized_spec_edges", raster)
    monkeypatch.setattr(rendering, "_HYBRID_MAX_RASTER_DIMENSION", 32)
    figure, axis = plt.subplots(figsize=(4, 9), dpi=100)
    try:
        feeds = [SpecEdge(0, 0, 1, 5, 0.5, THEME["edge_entry"], role="routing-entry")] * 513
        rendering.draw_spec(axis, RenderSpec(edges=feeds, width=2, height=8))
        bounds = axis.get_window_extent()
        assert captured[0]["pixel_width"] == math.ceil(bounds.width)
        assert captured[0]["pixel_height"] == math.ceil(bounds.height)
        assert captured[0]["pixel_height"] > 600
    finally:
        plt.close(figure)


def test_density_keeps_gradation_in_overlapping_macro_fans() -> None:
    edges = [SpecEdge(x, 0.1, x, 0.9, 1.0, THEME["edge_macro"], alpha=0.5) for x, count in ((0.2, 1), (0.5, 8), (0.8, 64)) for _ in range(count)]
    image, included = rendering._rasterized_spec_edges(RenderSpec(edges=edges), pixel_width=100, pixel_height=100, x_range=(0.0, 1.0), y_range=(0.0, 1.0))
    peaks = [int(image[10:90, x - 2 : x + 3, 3].max()) for x in (20, 50, 80)]
    assert included == 73
    assert 0 < peaks[0] < peaks[1] < peaks[2] <= round(0.5 * 255)


def test_medium_scenes_keep_curves_and_fine_markers_across_threshold() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PathCollection
    from matplotlib.patches import ConnectionStyle, FancyArrowPatch

    for count in (512, 513):
        figure, axis = plt.subplots(figsize=(4, 4), dpi=100)
        edge = SpecEdge(0, 0, 1, 1, 0.5, THEME["edge_negative"], role="forward-negative", signed_weight=-1)
        spec = RenderSpec(edges=[edge] * count, nodes=[rendering.SpecNode(0, 0, THEME["node_input"])], width=100, height=100)
        try:
            rendering.draw_spec(axis, spec)
            if count == 512:
                arrow = axis.patches[0]
                assert isinstance(arrow, FancyArrowPatch)
                connection = arrow.get_connectionstyle()
                assert isinstance(connection, ConnectionStyle.Arc3)
                assert connection.rad == rendering._edge_curve(edge)
            else:
                paths = [path for collection in axis.collections if isinstance(collection, LineCollection) for path in collection.get_segments()]
                assert len(paths) == count
                assert all(len(path) > 2 for path in paths)
                assert all(np.any(np.abs(path[:, 0] - path[:, 1]) > 0) for path in paths)
            sizes = [s for collection in axis.collections if isinstance(collection, PathCollection) for s in collection.get_sizes()]
            assert max(sizes) < 1  # overview dots can shrink below the old 2.2-point floor
        finally:
            plt.close(figure)


def test_palette_separates_negative_nested_and_macro_in_every_key() -> None:
    from versal.rendering_density import _flow_color
    from versal.rendering_overmind import _overmind_legend_entries

    palette = {role: colors.to_rgb(THEME[key]) for role, key in (("negative", "edge_negative"), ("nested", "edge_callout"), ("macro", "edge_macro"))}
    hue = {role: rgb_to_hsv(*rgb)[0] * 360 for role, rgb in palette.items()}
    assert 0 < hue["negative"] < 20 < hue["nested"] < 45
    assert 220 < hue["macro"] < 290
    assert hue["nested"] - hue["negative"] > 12
    edges = [
        SpecEdge(0, 0, 1, 1, 1, THEME[key], role=role) for key, role in (("edge_negative", "forward-negative"), ("edge_callout", "nested-network"), ("edge_macro", "macro-implied"))
    ]
    task_key = {label: colors.to_rgb(color) for color, label in rendering._potential_flow_key(RenderSpec(edges=edges, flow_label="potential influence flow"))}
    overmind_key = {label: colors.to_rgb(params["color"]) for kind, params, label in _overmind_legend_entries() if kind == "edge"}
    assert task_key == palette
    assert all(overmind_key[role] == rgb for role, rgb in palette.items())
    assert _flow_color(rendering._FlowStats(count=1, magnitude=1, signed=-1), colors)[:3] == pytest.approx(palette["negative"])

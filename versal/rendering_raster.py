"""
Native-resolution edge layers with bounded, overlapping antialiased working tiles.
"""

import math
from collections import Counter
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from versal.rendering import RenderSpec


def _composite(destination: Any, coverage: Any, color: str, alpha_byte: int, density_span: int) -> None:
    """
    Cap each semantic layer's opacity without normalizing tiles independently.
    """
    import numpy as np
    from matplotlib.colors import to_rgb

    # Retain fine strands at low density and a gradual glow where fans overlap. Clipping at
    # one connection produced flat sheets; normalizing each tile produced visible seams.
    visibility = 0.2 * np.clip(coverage, 0.0, 1.0) + 0.8 * np.clip(np.log1p(coverage) / math.log1p(density_span), 0.0, 1.0)
    source_alpha = visibility * (alpha_byte / 255.0)
    behind_alpha = destination[:, :, 3].astype(np.float32) / 255.0 * (1.0 - source_alpha)
    combined_alpha = source_alpha + behind_alpha
    denominator = np.maximum(combined_alpha, 1e-9)
    for channel, value in enumerate(to_rgb(color)):
        combined = (value * 255.0 * source_alpha + destination[:, :, channel] * behind_alpha) / denominator
        destination[:, :, channel] = np.rint(combined).astype(np.uint8)
    destination[:, :, 3] = np.rint(combined_alpha * 255.0).astype(np.uint8)


def rasterized_edges(
    spec: "RenderSpec",
    *,
    pixel_width: int,
    pixel_height: int,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    points_to_pixels: float,
) -> tuple[Any, int]:
    """
    Keep the final pixel grid intact while limiting each aggregation to a working tile.

    A halo covers antialiased strokes across tile boundaries. Coverage has one fixed transfer
    function for the entire layer, so changing tile or chunk sizes cannot introduce seams.
    Widths are quantized to eighths of a point; color and opacity retain their semantic roles.
    """
    import datashader as ds
    import numpy as np
    import pandas as pd

    from versal import rendering

    width, height = max(pixel_width, 2), max(pixel_height, 2)
    dx, dy = (x_range[1] - x_range[0]) / width, (y_range[1] - y_range[0]) / height
    pixels_per_unit = min(1.0 / dx, 1.0 / dy)
    result = np.zeros((height, width, 4), dtype=np.uint8)
    groups: dict[tuple[str, int], dict[float, list[tuple[float, float, float, float]]]] = {}
    counts: Counter[tuple[str, int]] = Counter()
    included = 0
    for edge in spec.edges:
        alpha = max(0.0, min(float(edge.alpha), 1.0))
        if alpha <= 0:
            continue
        stroke = max(0.125, round(min(edge.width, 1.2) * 8) / 8) * points_to_pixels
        visual = (edge.color, round(alpha * 255))
        rows = groups.setdefault(visual, {}).setdefault(stroke, [])
        counts[visual] += 1
        rows.extend(rendering._edge_segments(edge, pixels_per_unit, points_to_pixels))
        included += 1

    for (color, alpha_byte), strokes in groups.items():
        density_span = min(counts[color, alpha_byte], 256)
        halo = math.ceil(max(strokes) / 2) + 2
        maximum = max(2 * halo + 1, rendering._HYBRID_MAX_RASTER_DIMENSION)
        tile_width = max(1, min(width, maximum - 2 * halo))
        tile_height = max(1, min(height, maximum - 2 * halo, rendering._HYBRID_MAX_RASTER_PIXELS // (tile_width + 2 * halo) - 2 * halo))
        arrays = [(stroke, np.asarray(rows, dtype=np.float64).reshape(-1, 4)) for stroke, rows in strokes.items()]
        strokes.clear()
        for y0 in range(0, height, tile_height):
            y1 = min(y0 + tile_height, height)
            low_y, high_y = max(0, y0 - halo), min(height, y1 + halo)
            tile_y = (y_range[0] + low_y * dy, y_range[0] + high_y * dy)
            for x0 in range(0, width, tile_width):
                x1 = min(x0 + tile_width, width)
                low_x, high_x = max(0, x0 - halo), min(width, x1 + halo)
                tile_x = (x_range[0] + low_x * dx, x_range[0] + high_x * dx)
                canvas = ds.Canvas(plot_width=high_x - low_x, plot_height=high_y - low_y, x_range=tile_x, y_range=tile_y)
                aggregate = None
                for stroke, segments in arrays:
                    visible = (
                        (np.minimum(segments[:, 0], segments[:, 2]) <= tile_x[1])
                        & (np.maximum(segments[:, 0], segments[:, 2]) >= tile_x[0])
                        & (np.minimum(segments[:, 1], segments[:, 3]) <= tile_y[1])
                        & (np.maximum(segments[:, 1], segments[:, 3]) >= tile_y[0])
                    )
                    selected = segments[visible]
                    for start in range(0, len(selected), rendering._DENSITY_EDGE_CHUNK):
                        frame = pd.DataFrame(selected[start : start + rendering._DENSITY_EDGE_CHUNK], columns=["x0", "y0", "x1", "y1"])
                        frame["weight"] = 1.0
                        aggregate = rendering._accumulate_density_lines(canvas, frame, ds, np, aggregate, line_width=stroke)
                if aggregate is not None:
                    coverage = aggregate.data[y0 - low_y : y1 - low_y, x0 - low_x : x1 - low_x][::-1]
                    _composite(result[height - y1 : height - y0, x0:x1], coverage, color, alpha_byte, density_span)
    return result, included

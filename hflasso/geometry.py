##start##
"""CA plane/polygon threading criterion from the existing lasso evaluator.

This is a geometric screen, not a mathematical topological invariant.
No experimental/reference structure is used for output selection.
"""

import math
import numpy as np


def point_in_polygon(point, polygon):
    x, y = float(point[0]), float(point[1])
    inside = False
    for i in range(len(polygon)):
        x1, y1 = map(float, polygon[i])
        x2, y2 = map(float, polygon[(i + 1) % len(polygon)])
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if (abs(cross) < 1e-9 and min(x1, x2) - 1e-9 <= x <= max(x1, x2) + 1e-9
                and min(y1, y2) - 1e-9 <= y <= max(y1, y2) + 1e-9):
            return True
        if (y1 > y) != (y2 > y):
            x_intersect = (x2 - x1) * (y - y1) / ((y2 - y1) + 1e-12) + x1
            if x < x_intersect:
                inside = not inside
    return inside


def crossings(residues, ring_length, loop_length):
    ca = np.array([r['atoms']['CA'][0] for r in residues], dtype=float)
    ring = ca[:ring_length]
    center = ring.mean(axis=0)
    _, singular, vh = np.linalg.svd(ring - center)
    if len(singular) < 2 or singular[1] < 1e-6:
        raise ValueError('Degenerate ring: cannot define a threading plane.')
    normal, axes = vh[-1], vh[:2]
    polygon = (ring - center) @ axes.T
    hits = []
    # Preserve the historical 1-based tail_start = ring_length + loop_length.
    for i in range(ring_length + loop_length - 1, len(ca) - 1):
        d0, d1 = (ca[i:i + 2] - center) @ normal
        if d0 != d1 and d0 * d1 <= 0:
            t = d0 / (d0 - d1)
            intersection = ca[i] + t * (ca[i + 1] - ca[i])
            if -1e-6 <= t <= 1 + 1e-6 and point_in_polygon(
                    (intersection - center) @ axes.T, polygon):
                hits.append((i + 1, i + 2))
    return hits


def evaluate(residues, ring_length, loop_length):
    if not 3 <= ring_length < len(residues) or not 1 <= loop_length < len(residues) - ring_length:
        raise ValueError('Invalid ring/loop annotation.')
    donor = residues[ring_length - 1]
    atom = {'ASP': 'CG', 'GLU': 'CD'}.get(donor['name'])
    if atom is None or atom not in donor['atoms'] or 'N' not in residues[0]['atoms']:
        raise ValueError('Missing N-terminal N or Asp CG / Glu CD isopeptide endpoint.')
    iso = float(np.linalg.norm(residues[0]['atoms']['N'][0] - donor['atoms'][atom][0]))
    hits = crossings(residues, ring_length, loop_length)
    return {
        'strict_threading': bool(hits),
        'crossing_segments': [list(x) for x in hits],
        'isopeptide_distance_A': iso,
        'success': bool(hits) and math.isfinite(iso) and iso < 4.0,
    }
##end##

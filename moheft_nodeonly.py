"""Support module of the WARES simulator."""
from __future__ import annotations
import numpy as np
def _nondominated_indices(points: np.ndarray) -> list[int]:
    order = np.lexsort((points[:, 1], points[:, 0]))
    keep = []
    best_energy = np.inf
    for idx in order:
        if points[idx, 1] < best_energy:
            keep.append(int(idx))
            best_energy = points[idx, 1]
    return keep
def _crowding_select(points: np.ndarray, indices: list[int], limit: int) -> list[int]:
    if len(indices) <= limit:
        return indices
    local = points[indices]
    distance = np.zeros(len(indices), dtype=float)
    for objective in range(2):
        order = np.argsort(local[:, objective])
        distance[order[0]] = np.inf
        distance[order[-1]] = np.inf
        span = max(local[order[-1], objective] - local[order[0], objective], 1e-12)
        for j in range(1, len(order) - 1):
            distance[order[j]] += (local[order[j + 1], objective] - local[order[j - 1], objective]) / span
    chosen = np.argsort(-distance)[:limit]
    return [indices[int(i)] for i in chosen]

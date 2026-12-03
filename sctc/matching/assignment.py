"""Partial assignment with explicit unmatched states (Hungarian algorithm)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def assign_with_unmatched(cost: np.ndarray, unmatched_cost: float) -> np.ndarray:
    """Minimum-cost partial matching; any row or column may stay unmatched at ``unmatched_cost``.

    The (N + M) x (N + M) augmented matrix places the real costs top-left,
    ``unmatched_cost`` on the diagonals of the two dummy blocks and zero in the
    dummy-dummy block (Kuhn 1955; Munkres 1957).  Pairs whose cost is not
    below ``unmatched_cost`` are dropped.
    """
    matrix = np.asarray(cost, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("cost must be a 2-D array")
    rows_n, cols_n = matrix.shape
    if rows_n == 0 or cols_n == 0:
        return np.empty((0, 2), dtype=int)
    size = rows_n + cols_n
    augmented = np.full((size, size), max(1000000.0, unmatched_cost + 1000.0), dtype=float)
    augmented[:rows_n, :cols_n] = matrix
    augmented[rows_n:, cols_n:] = 0.0
    for row in range(rows_n):
        augmented[row, cols_n + row] = unmatched_cost
    for col in range(cols_n):
        augmented[rows_n + col, col] = unmatched_cost
    rows, cols = linear_sum_assignment(augmented)
    real = (rows < rows_n) & (cols < cols_n)
    rows, cols = rows[real], cols[real]
    keep = matrix[rows, cols] < unmatched_cost
    return np.column_stack([rows[keep], cols[keep]]).astype(int, copy=False)

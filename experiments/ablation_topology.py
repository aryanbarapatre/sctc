"""ABLATION ONLY: the 32-D persistence-surface block removed from SCTC after diagnostic D6.

The release descriptor is the 48-D RCH block alone.  This module keeps the removed
block so that the topology ablation can be re-run; it needs GUDHI.


For anchor i, the marked point cloud consists of the anchor mark
(0, 0, e, 0) and, for its k nearest neighbours within R, the points
(u_ij / R, e cos beta_ij, e sin beta_ij) in the anchor frame, with
e = ``orientation_embedding``.  The Vietoris--Rips persistence diagrams
H0 and H1 of this cloud (GUDHI) are mapped to persistence surfaces on a
g x g grid in birth--persistence coordinates with Gaussian kernels of width
``persistence_sigma``, weighted by persistence (Adams et al., 2017).
The two surfaces are concatenated and normalised to unit length.
"""
from __future__ import annotations

import numpy as np

from sctc.config import DESCRIPTOR

ORIENTATION_EMBEDDING, GRID, SIGMA, EXTENT, TOPOLOGY_DIM = 0.25, 4, 0.12, 1.5, 32
from sctc.types import wrap_angle


def _pairwise(points: np.ndarray) -> np.ndarray:
    diff = points[:, None, :] - points[None, :, :]
    return np.linalg.norm(diff, axis=2)


def persistence(cloud: np.ndarray):
    """H0 and H1 diagrams of the Vietoris--Rips filtration of ``cloud`` (GUDHI)."""
    import gudhi
    points = np.asarray(cloud, dtype=float)
    if len(points) == 0:
        return np.empty((0, 2)), np.empty((0, 2))
    maximum = float(np.max(_pairwise(points))) if len(points) > 1 else 0.0
    tree = gudhi.RipsComplex(points=points, max_edge_length=maximum).create_simplex_tree(max_dimension=2)
    tree.persistence()
    return tuple(np.asarray(tree.persistence_intervals_in_dimension(dim), dtype=float) for dim in range(2))


def persistence_surface(diagram: np.ndarray) -> np.ndarray:
    grid, sigma, extent = GRID, SIGMA, EXTENT
    dgm = np.asarray(diagram, dtype=float)
    if dgm.size == 0:
        return np.zeros(grid * grid)
    dgm = dgm.reshape(-1, 2)
    finite = dgm[np.isfinite(dgm).all(axis=1)]
    if len(finite) == 0:
        return np.zeros(grid * grid)
    births = np.clip(finite[:, 0], 0.0, extent)
    life = np.clip(finite[:, 1] - finite[:, 0], 0.0, extent)
    keep = life > 1e-09
    births, life = births[keep], life[keep]
    if len(births) == 0:
        return np.zeros(grid * grid)
    centers = (np.arange(grid, dtype=float) + 0.5) * (extent / grid)
    bx, py = np.meshgrid(centers, centers, indexing="xy")
    image = np.zeros((grid, grid))
    for birth, persistence_value in zip(births, life):
        image += persistence_value * np.exp(-((bx - birth) ** 2 + (py - persistence_value) ** 2) / (2.0 * sigma ** 2))
    return image.ravel()


def marked_cloud(anchor: int, points: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Anchor mark followed by the k nearest neighbours within R, in the anchor frame."""
    delta = points - points[anchor]
    distance = np.linalg.norm(delta, axis=1)
    order = np.argsort(distance, kind="mergesort")
    neighbors = [int(j) for j in order if j != anchor and distance[j] <= DESCRIPTOR.neighborhood_radius]
    neighbors = neighbors[:DESCRIPTOR.neighborhood_k]
    if not neighbors:
        return np.empty((0, 4))
    idx = np.asarray(neighbors, dtype=int)
    c, s = float(np.cos(angles[anchor])), float(np.sin(angles[anchor]))
    rel = delta[idx]
    local = np.column_stack([c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]])
    local /= DESCRIPTOR.neighborhood_radius
    beta = np.asarray(wrap_angle(angles[idx] - angles[anchor]), dtype=float)
    e = ORIENTATION_EMBEDDING
    marked = np.column_stack([local, e * np.cos(beta), e * np.sin(beta)])
    return np.vstack([np.array([[0.0, 0.0, e, 0.0]]), marked])


def raw_surface(anchor: int, points: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Unnormalised 32-D surface of one anchor (zero when it has no neighbour)."""
    cloud = marked_cloud(anchor, points, angles)
    if len(cloud) < 2:
        return np.zeros(TOPOLOGY_DIM)
    h0, h1 = persistence(cloud)
    return np.concatenate([persistence_surface(h0), persistence_surface(h1)])


def topology_rows(points, angles) -> np.ndarray:
    """Unit-normalised surfaces for every minutia of a template."""
    from sctc.descriptor.rch import normalise_rows
    points = np.asarray(points, float)
    angles = np.asarray(angles, float)
    rows = np.zeros((len(points), TOPOLOGY_DIM))
    for anchor in range(len(points)):
        rows[anchor] = raw_surface(anchor, points, angles)
    return normalise_rows(rows)


def topology_vector(anchor: int, points, angles) -> np.ndarray:
    """Unit-normalised surface of one anchor (single-vector normalisation, used by the view bank)."""
    value = raw_surface(anchor, np.asarray(points, float), np.asarray(angles, float))
    norm = float(np.linalg.norm(value))
    return value / norm if norm > 1e-12 else np.zeros_like(value)

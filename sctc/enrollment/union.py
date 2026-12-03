"""Union reference from three enrollment impressions.

1. Every pair of valid impressions is compared; a pair is *accepted* when its
   score is >= ``pair_floor`` with >= ``pair_min_matches`` correspondences.
2. The reference impression maximises the sum of its accepted pair scores;
   each other impression is aligned to it directly, or through the third
   impression when both of those pairs are accepted, and is excluded otherwise.
3. Correspondences of accepted pairs with local affinity >= ``edge_floor``
   are merged in decreasing affinity by a union--find that never joins two
   observations of one impression; a three-observation track is kept only when
   all three direct correspondences exist.
4. Each track becomes an entry: quality-weighted mean position, circular mean
   direction, median descriptor, envelope = (min of lowers, max of uppers),
   and reliability (Eq. E1)
       rho = mean(q) (m / 3) mean(r) exp(-(pos_rms / 8)^2 - (ang_rms / 15 deg)^2).
5. Aligned minutiae in no track become single-observation entries unless an
   entry lies within 6 px and 30 degrees.
6. Entries are ordered by rho (tracks), then single observations by quality,
   and capped at ``max_entries``.  Fewer than ``min_entries`` -> failure.

Each entry carries the eight enrollment-only features of Eq. (E2), used by
the survival model.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np

from sctc import keys
from sctc.config import ENROLLMENT
from sctc.descriptor.views import overlap_retention
from sctc.matching.matcher import compare, local_affinity
from sctc.types import RigidTransform, Template, wrap_angle

FEATURES = ("observation_fraction", "track_reliability", "minimum_quality", "mean_quality",
            "mean_pair_affinity", "overlap_retention", "normalised_radius", "quality_affinity")


class EnrollmentError(RuntimeError):
    """Enrollment cannot produce a valid reference; no record is created."""


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class _Tracks:
    """Union--find over (impression, minutia) nodes that never merges two nodes of one impression."""

    def __init__(self):
        self.parent: dict = {}
        self.scans: dict = {}

    def _add(self, node):
        if node not in self.parent:
            self.parent[node] = node
            self.scans[node] = {node[0]}

    def find(self, node):
        self._add(node)
        root = node
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[node] != node:
            self.parent[node], node = root, self.parent[node]
        return root

    def union(self, left, right) -> bool:
        a, b = self.find(left), self.find(right)
        if a == b:
            return True
        if self.scans[a] & self.scans[b]:
            return False
        root, child = sorted((a, b))
        self.parent[child] = root
        self.scans[root] = self.scans[a] | self.scans[b]
        del self.scans[child]
        return True

    def components(self):
        grouped: dict = {}
        for node in sorted(self.parent):
            grouped.setdefault(self.find(node), []).append(node)
        return tuple(tuple(sorted(nodes)) for _, nodes in sorted(grouped.items()))


def circular_mean(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.mod(np.arctan2(float(np.sum(weights * np.sin(values))), float(np.sum(weights * np.cos(values)))),
                        2.0 * np.pi))


def type_mode(values: np.ndarray, weights: np.ndarray) -> float:
    known = values > 0
    if not np.any(known):
        return 0.0
    totals: dict[int, float] = {}
    for value, weight in zip(values[known], weights[known]):
        totals[int(value)] = totals.get(int(value), 0.0) + float(weight)
    return float(min(totals, key=lambda value: (-totals[value], value)))


@dataclass(frozen=True)
class UnionReference:
    template: Template               # entries as a template (position, direction, type, quality, descriptor, envelope)
    entry_ids: tuple[str, ...]
    observations: np.ndarray         # m_e in {1, 2, 3}
    members: tuple                   # ((impression, minutia index), ...) per entry
    features: np.ndarray             # (E, 8), Eq. (E2)
    transforms: dict                 # impression -> RigidTransform into the reference frame
    reference_scan: int

    def __post_init__(self):
        n = self.template.count
        if not ENROLLMENT.min_entries <= n <= ENROLLMENT.max_entries:
            raise ValueError("invalid union reference size")
        if len(self.entry_ids) != n or len(set(self.entry_ids)) != n or len(self.members) != n:
            raise ValueError("invalid union entry identifiers")
        if np.shape(self.observations) != (n,) or np.shape(self.features) != (n, len(FEATURES)):
            raise ValueError("invalid union arrays")

    @property
    def count(self) -> int:
        return self.template.count


def _alignment(valid, accepted, results):
    totals = {s: sum(results[p].score for p in accepted if s in p) for s in valid}
    reference = min(valid, key=lambda s: (-totals[s], s))

    def direct(s, r):
        pair = (min(s, r), max(s, r))
        if pair not in accepted:
            return None
        t = results[pair].transform                  # maps pair[1] -> pair[0]
        return t if pair == (r, s) else t.inverse()

    transforms = {reference: RigidTransform()}
    for s in valid:
        if s == reference:
            continue
        t = direct(s, reference)
        if t is None:
            for u in valid:
                if u in (s, reference):
                    continue
                first, second = direct(s, u), direct(u, reference)
                if first is not None and second is not None:
                    t = second.after(first)
                    break
        if t is not None:
            transforms[s] = t
    return reference, transforms


def build_union_reference(templates, *, singletons: bool = True,
                          max_entries: int = ENROLLMENT.max_entries) -> UnionReference:
    """Union reference of exactly three impression templates (each with a view envelope)."""
    values = tuple(templates)
    if len(values) != 3:
        raise ValueError("enrollment requires exactly three impressions")
    valid = [s for s, t in enumerate(values) if isinstance(t, Template) and t.valid]
    if len(valid) < 2:
        raise EnrollmentError("fewer_than_two_valid_impressions")
    if any(values[s].lower is None for s in valid):
        raise ValueError("enrollment templates need a view envelope")
    results = {(i, j): compare(values[i], values[j]) for i in valid for j in valid if i < j}
    accepted = {p for p, r in results.items()
                if r.score >= ENROLLMENT.pair_floor and r.matched_count >= ENROLLMENT.pair_min_matches}
    if not accepted:
        raise EnrollmentError("no_aligned_enrollment_pair")
    reference, transforms = _alignment(valid, accepted, results)
    aligned = tuple(sorted(transforms))
    edges, direct, affinity = [], set(), {}
    for (i, j) in sorted(accepted):
        if i not in transforms or j not in transforms:
            continue
        result = results[i, j]
        for (a, b), r in zip(result.correspondences, local_affinity(values[i], values[j], result)):
            if r < ENROLLMENT.edge_floor:
                continue
            left, right = (i, int(a)), (j, int(b))
            key = frozenset((left, right))
            direct.add(key)
            affinity[key] = float(r)
            edges.append((float(r), left, right))
    tracks = _Tracks()
    for _, left, right in sorted(edges, key=lambda x: (-x[0], x[1], x[2])):
        tracks.union(left, right)
    retention = {s: overlap_retention(values[s]) for s in aligned}
    rows, used = [], set()
    for component in tracks.components():
        if len(component) < 2:
            continue
        pair_keys = [frozenset((component[a], component[b])) for a in range(len(component))
                     for b in range(a + 1, len(component))]
        if len(component) == 3 and any(k not in direct for k in pair_keys):
            continue
        p = np.array([transforms[s].apply_points(values[s].points[i:i + 1])[0] for s, i in component])
        a = np.array([transforms[s].apply_angles(values[s].angles[i:i + 1])[0] for s, i in component])
        q = np.maximum(np.array([values[s].quality[i] for s, i in component]), 1e-6)
        w = q / q.sum()
        point, angle = np.sum(p * w[:, None], axis=0), circular_mean(a, w)
        pos_rms = np.sqrt(np.sum(w * np.sum((p - point) ** 2, axis=1)))
        angle_rms = np.sqrt(np.sum(w * np.asarray(wrap_angle(a - angle)) ** 2))
        pair_affinity = float(np.mean([affinity[k] for k in pair_keys if k in affinity]))
        rho = float(np.clip(q.mean() * (len(component) / 3) * pair_affinity
                            * np.exp(-(pos_rms / ENROLLMENT.track_position_scale) ** 2
                                     - (angle_rms / ENROLLMENT.track_angle_scale) ** 2), 0, 1))
        rows.append({"members": component, "point": point, "angle": angle, "rho": rho, "q_min": float(q.min()),
                     "type": type_mode(np.array([values[s].types[i] for s, i in component]), q),
                     "quality": float(q.mean()), "pair_affinity": pair_affinity,
                     "retention": float(np.mean([retention[s][i] for s, i in component])),
                     "geometry": np.median([values[s].geometry[i] for s, i in component], axis=0),
                     "lower": np.min([values[s].lower[i] for s, i in component], axis=0),
                     "upper": np.max([values[s].upper[i] for s, i in component], axis=0)})
        used.update(component)
    rows.sort(key=lambda x: (-x["rho"], -len(x["members"]), x["point"][0], x["point"][1]))
    entries = list(rows)
    if singletons:
        candidates = []
        for s in aligned:
            pts = transforms[s].apply_points(values[s].points)
            angs = transforms[s].apply_angles(values[s].angles)
            for i in range(values[s].count):
                if (s, i) in used:
                    continue
                q = float(values[s].quality[i])
                candidates.append({"members": ((s, i),), "point": pts[i], "angle": float(angs[i]), "rho": 0.0,
                                   "q_min": q, "type": float(values[s].types[i]), "quality": q,
                                   "pair_affinity": 0.0, "retention": float(retention[s][i]),
                                   "geometry": values[s].geometry[i],
                                   "lower": values[s].lower[i], "upper": values[s].upper[i]})
        candidates.sort(key=lambda x: (-x["quality"], x["members"]))
        for cand in candidates:
            if len(entries) >= max_entries:
                break
            if not any(np.linalg.norm(cand["point"] - e["point"]) <= ENROLLMENT.dedup_radius
                       and abs(wrap_angle(cand["angle"] - e["angle"])) <= ENROLLMENT.dedup_angle for e in entries):
                entries.append(cand)
    entries = entries[:max_entries]
    if len(entries) < ENROLLMENT.min_entries:
        raise EnrollmentError(f"insufficient_union_entries:{len(entries)}")

    def stack(key):
        return np.array([e[key] for e in entries])
    points, quality = stack("point"), stack("quality")
    centre = np.average(points, axis=0, weights=np.maximum(quality, 1e-6))
    radius = np.linalg.norm(points - centre, axis=1)
    rms = float(np.sqrt(np.mean(radius ** 2))) or 1.0
    observations = np.array([len(e["members"]) for e in entries])
    features = np.column_stack([observations / 3.0, stack("rho"), stack("q_min"), quality, stack("pair_affinity"),
                                stack("retention"), radius / rms, stack("q_min") * stack("pair_affinity")])
    template = Template(points, stack("angle"), stack("type"), quality, stack("geometry"), 500.0, None,
                        stack("lower"), stack("upper"))
    ids = tuple("u-" + hashlib.sha256(canonical([keys.DOMAINS.algorithm, [list(x) for x in e["members"]]])).hexdigest()[:16]
                for e in entries)
    return UnionReference(template, ids, observations, tuple(tuple(e["members"]) for e in entries), features,
                          dict(transforms), reference)

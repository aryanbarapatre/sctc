"""Design-diagnostic engine: one configurable SCTC pipeline for the Phase 2 diagnostics.

Two layers:

1. ``build_cache`` (expensive, fold-independent): for every record of a database,
   the per-impression enrollment observations of each entry, and for every
   attempt and pose, the probe read locations, probe descriptors and probe-only
   regressors under a reading mode.
2. ``evaluate`` (cheap, fold-dependent): leave-one-database-out statistics
   (tau, sigma_0, survival, symbol-error calibration, byte model, symbol law,
   tilt), enrollment of the test records, symbol decisions, retention and the
   exact release decision (DESIGN_PROTOCOL section 0).

Reading modes: ``matched`` (matcher pairs, minutia descriptors), ``blind_pairs``
(position/direction pairs under the pose, minutia descriptors), ``anchor``
(pose-transferred anchors, Eq. A1), ``hybrid`` (anchors refined to the
blind-paired minutia when one exists).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import pickle

import numpy as np

from common import (APP_ID, RESULTS, load_template, match_from_dict, read_json, record_material)
from sctc.coding.bits import (DIMENSION, PAIR_A, PAIR_B, PAIRS, STRUCTURAL_ZERO, enrollment_bit, keyed_pool, pack,
                              stability_margin)
from sctc.coding.reliability import family, predictive_flip, sigma0_from_differences
from sctc.coding.release import release_probability
from sctc.config import CODE, DESCRIPTOR, MATCHER
from sctc.descriptor.anchors import anchor_descriptors, convex_hull, coverage, inside_hull
from sctc.keys import entry_label, key_material
from sctc.logistic import fit_logistic
from sctc.matching.matcher import descriptor_distances
from sctc.matching.pairing import blind_pairs, pose_list
from sctc.types import RigidTransform, wrap_angle

REFERENCE = RESULTS / "reference"     # 48-D release package (results/reference_pipeline.py)
FINGERS = tuple(range(101, 111))
PROBES = (4, 5, 6, 7, 8)
GRID = np.array([(x, y) for x in np.linspace(-1, 1, 7) for y in np.linspace(-1, 1, 7) if x * x + y * y <= 1.0])
VALID_PAIRS = np.array([i for i, (a, b) in enumerate(PAIRS) if a not in STRUCTURAL_ZERO and b not in STRUCTURAL_ZERO])
CLASSES = ("matched", "covered", "uncovered")


@dataclass(frozen=True)
class Reading:
    mode: str = "matched"            # matched | blind_pairs | anchor | hybrid
    r0: float = 12.0
    atom_radius: float = DESCRIPTOR.atom_radius
    topology: bool = False           # retained in cache keys only; the release descriptor has no topology block
    poses: int = 1
    n_min: int = 4
    matcher: str = "full"            # full | geometry (topology weight 0, for D6)
    presence: tuple = ()             # () or (w0, w1): q_j = s(w0 + w1 quality_j)  (D11, Eq. A2)

    @property
    def key(self) -> str:
        extra = ("" if self.matcher == "full" else f"-m{self.matcher}") +             ("" if not self.presence else "-p" + "_".join(f"{w:.4f}" for w in self.presence))
        if self.mode in ("matched", "blind_pairs"):
            return f"{self.mode}-H{self.poses}{extra}"
        return f"{self.mode}-r{self.r0:g}-s{self.atom_radius:.3f}-t{int(self.topology)}-H{self.poses}{extra}"

    def presence_of(self, quality):
        if not self.presence:
            return None
        return 1.0 / (1.0 + np.exp(-(self.presence[0] + self.presence[1] * np.asarray(quality, float))))


@dataclass(frozen=True)
class Variant:
    name: str
    reading: Reading = field(default_factory=Reading)
    bits: str = "envelope"            # envelope | pflip | conventional (tau = 0, first stable pairs; baseline B1)
    transfer: bool = False            # remove stable bits with predicted transfer > 0 (D10b)
    retention: str = "affinity"       # affinity | blind | none
    length: str = "variable"          # variable | fixed48_rr (round robin, B1) | fixed48_rel (survival order, B2)
    schedule: tuple = (0, 4, 8, 16, 32)


# ============================================================================ inputs
def source(matcher: str = "full"):
    return REFERENCE if matcher == "full" else RESULTS / "design" / f"matcher_{matcher}"


def references(dataset_id, matcher: str = "full"):
    return pickle.loads((source(matcher) / "references" / f"{dataset_id}.pkl").read_bytes())


def matches(dataset_id, matcher: str = "full"):
    return read_json(source(matcher) / "matches" / f"{dataset_id}.json")   # identifier-independent


def gate(match) -> bool:
    return match.score >= CODE.gate and match.matched_count >= CODE.min_correspondences


def _probe_regressors(location, probe):
    """Neighbour count within R, share of the disk inside the probe hull, mean neighbour quality."""
    distance = np.linalg.norm(probe.points - location, axis=1)
    near = distance <= DESCRIPTOR.neighborhood_radius
    hull = convex_hull(probe.points)
    share = float(inside_hull(location + DESCRIPTOR.neighborhood_radius * GRID, hull).mean())
    return np.array([float(near.sum()), share, float(probe.quality[near].mean()) if near.any() else 0.0])


def _descriptor_of(points, angles, quality, anchor_xy, anchor_theta, reading: Reading):
    return anchor_descriptors(np.atleast_2d(anchor_xy), np.atleast_1d(anchor_theta), points, angles, quality,
                              r0=reading.r0, atom_radius=reading.atom_radius, presence=reading.presence_of(quality))


def _pad(descriptor, topology: bool):
    """The release descriptor is the 48-D RCH block (the topology block was removed after D6)."""
    return descriptor


# ============================================================================ enrollment observations
def enrollment_observations(dataset_id, finger, reference, reading: Reading):
    """Per entry: (m_e, 48) observations at the real enrollment impressions."""
    impressions = {s: load_template(dataset_id, f"{finger}_{s + 1}") for s in reference.transforms}
    t = reference.template
    obs = []
    if reading.mode in ("matched", "blind_pairs"):
        for e, members in enumerate(reference.members):
            obs.append(np.array([impressions[s].descriptor[i] for s, i in members]))
        return obs
    for e in range(reference.count):
        rows = []
        member = dict(reference.members[e])
        for s, transform in sorted(reference.transforms.items()):
            imp = impressions[s]
            inverse = transform.inverse()
            if reading.mode == "hybrid" and s in member:
                xy, theta = imp.points[member[s]], imp.angles[member[s]]
            else:
                xy = inverse.apply_points(t.points[e:e + 1])[0]
                theta = float(np.mod(t.angles[e] - transform.rotation, 2 * np.pi))
            if not coverage(xy[None, :], imp.points, n_min=reading.n_min)[0]:
                continue
            rows.append(_pad(_descriptor_of(imp.points, imp.angles, imp.quality, xy, theta, reading),
                             reading.topology)[0])
        obs.append(np.array(rows).reshape(-1, DIMENSION))
    return obs


# ============================================================================ probe reads
def read_probe(reference, probe, transform: RigidTransform, matched_pairs, reading: Reading):
    """Read entries of one attempt under one pose; returns a dict of arrays (one row per read entry)."""
    t = reference.template
    matched = {int(i): int(j) for i, j in matched_pairs}
    out = {"entry": [], "cls": [], "desc": [], "regress": [], "affinity": [], "quality": [], "lower": [],
           "upper": []}
    if reading.mode in ("matched", "blind_pairs"):
        if reading.mode == "matched":
            pairs = np.asarray(matched_pairs, int).reshape(-1, 2)
        else:
            pairs = blind_pairs(t.points, t.angles, probe.points, probe.angles, transform)
        if len(pairs):
            i, j = pairs[:, 0], pairs[:, 1]
            p = np.linalg.norm(t.points[i] - transform.apply_points(probe.points[j]), axis=1)
            o = np.abs(wrap_angle(t.angles[i] - transform.apply_angles(probe.angles[j])))
            if reading.matcher == "full":
                d = descriptor_distances(t, probe)[i, j]
            else:                                    # topology weight 0: geometry block only
                d = np.linalg.norm(t.geometry[i] - probe.geometry[j], axis=1)
            mismatch = (t.types[i] > 0) & (probe.types[j] > 0) & (t.types[i] != probe.types[j])
            r = np.exp(-0.5 * ((p / MATCHER.position_gate) ** 2 + (o / MATCHER.orientation_gate) ** 2
                               + (d / MATCHER.descriptor_gate) ** 2)) * np.where(mismatch,
                                                                                  MATCHER.type_mismatch_similarity, 1)
            for (e, jj), rr in zip(pairs, r):
                out["entry"].append(int(e))
                out["cls"].append(0 if matched.get(int(e)) == int(jj) else 1)
                out["desc"].append(probe.descriptor[jj])
                out["regress"].append(_probe_regressors(probe.points[jj], probe))
                out["affinity"].append(float(rr))
                out["quality"].append(float(probe.quality[jj]))
                out["lower"].append(probe.lower[jj])
                out["upper"].append(probe.upper[jj])
    else:
        inverse = transform.inverse()
        xy = inverse.apply_points(t.points)
        theta = np.mod(t.angles - transform.rotation, 2 * np.pi)
        covered = coverage(xy, probe.points, n_min=reading.n_min)
        refined = {}
        if reading.mode == "hybrid":
            for e, j in blind_pairs(t.points, t.angles, probe.points, probe.angles, transform):
                refined[int(e)] = int(j)
        rows = [e for e in range(reference.count) if covered[e]]
        if rows:
            locations = np.array([probe.points[refined[e]] if e in refined else xy[e] for e in rows])
            directions = np.array([probe.angles[refined[e]] if e in refined else theta[e] for e in rows])
            desc = anchor_descriptors(locations, directions, probe.points, probe.angles, probe.quality,
                                      r0=reading.r0, atom_radius=reading.atom_radius,
                                      presence=reading.presence_of(probe.quality))
            for k, e in enumerate(rows):
                out["entry"].append(e)
                out["cls"].append(0 if e in matched else 1)
                out["desc"].append(desc[k])
                out["regress"].append(_probe_regressors(locations[k], probe))
                out["affinity"].append(0.0)
                out["quality"].append(0.0)
    arrays = {k: np.array(v, dtype=float) for k, v in out.items() if k not in ("entry", "cls")}
    arrays["entry"] = np.array(out["entry"], dtype=int)
    arrays["cls"] = np.array(out["cls"], dtype=int)
    if not len(arrays["entry"]):
        arrays["desc"] = np.zeros((0, DIMENSION))
        arrays["regress"] = np.zeros((0, 3))
    return arrays


# ============================================================================ cache
def _cache_path(dataset_id, reading: Reading):
    return RESULTS / "design" / "cache" / reading.key / f"{dataset_id}.pkl"


_REFS: dict = {}
_MATCHES: dict = {}


def build_record(job):
    """Job (dataset_id, finger, reading) -> (dataset_id, finger, cached record)."""
    dataset_id, finger, reading = job
    source_key = (dataset_id, reading.matcher)
    if source_key not in _REFS:
        _REFS[source_key] = references(dataset_id, reading.matcher)
        _MATCHES[source_key] = matches(dataset_id, reading.matcher)
    refs, ms = _REFS[source_key], _MATCHES[source_key]
    reference, failure = refs[finger]
    if reference is None:
        return dataset_id, finger, {"failure": failure}
    entry = {"failure": None, "obs": enrollment_observations(dataset_id, finger, reference, reading), "reads": {}}
    if True:
        for pf in FINGERS:
            for imp in PROBES:
                stem = f"{pf}_{imp}"
                match = match_from_dict(ms[str(finger)][stem])
                probe = load_template(dataset_id, stem)
                poses = [(match.transform, match.correspondences)]
                if reading.poses > 1:
                    best = (float(match.transform.rotation), tuple(match.transform.translation))
                    others = [h for h in pose_list(match.hypotheses, reading.poses + 1)
                              if (float(h.transform.rotation), tuple(h.transform.translation)) != best]
                    poses += [(h.transform, h.correspondences) for h in others[:reading.poses - 1]]
                reads = [read_probe(reference, probe, transform, pairs, reading) for transform, pairs in poses]
                entry["reads"][stem] = {"gate": gate(match), "score": float(match.score),
                                        "matched": int(match.matched_count), "poses": reads}
    return dataset_id, finger, entry


def build_caches(datasets, reading: Reading, pool) -> None:
    """Build (or reuse) the read caches of ``datasets`` with a process pool."""
    todo = [d for d in datasets if not _cache_path(d, reading).exists()]
    jobs = [(d, f, reading) for d in todo for f in FINGERS]
    out: dict = {}
    for dataset_id, finger, record in pool.map(build_record, jobs):
        out.setdefault(dataset_id, {})[finger] = record
    for dataset_id, records in out.items():
        path = _cache_path(dataset_id, reading)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(records, protocol=pickle.HIGHEST_PROTOCOL))


def _population_job(job):
    dataset_id, reading = job
    population_descriptors(dataset_id, reading)
    return dataset_id


def load_cache(dataset_id, reading: Reading):
    return pickle.loads(_cache_path(dataset_id, reading).read_bytes())


# ============================================================================ population statistics
def population_descriptors(dataset_id, reading: Reading):
    """Descriptors of every valid minutia of every image under the reading operator (for tau, mu, Sigma)."""
    path = RESULTS / "design" / "population" / (reading.key.split("-H")[0]) / f"{dataset_id}.npy"
    if path.exists():
        return np.load(path)
    rows = []
    for f in FINGERS:
        for i in range(1, 9):
            t = load_template(dataset_id, f"{f}_{i}")
            if not t.valid:
                continue
            if reading.mode in ("matched", "blind_pairs"):
                rows.append(t.descriptor)
            else:
                rows.append(anchor_descriptors(t.points, t.angles, t.points, t.angles, t.quality, r0=reading.r0,
                                               atom_radius=reading.atom_radius, presence=reading.presence_of(t.quality)))
    out = np.vstack(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


# ============================================================================ view envelope at anchors (D4)
def anchor_envelope(dataset_id, finger, reference, reading: Reading):
    """(lower, upper) per entry: min/max over covering impressions of the 10%/90% quantiles of the 17-view bank."""
    from sctc.descriptor.views import view_members
    impressions = {s: load_template(dataset_id, f"{finger}_{s + 1}") for s in reference.transforms}
    t = reference.template
    lower = np.full((reference.count, DIMENSION), -10.0)
    upper = np.full((reference.count, DIMENSION), 10.0)
    members = {s: view_members(imp.points, imp.angles, imp.quality) for s, imp in impressions.items()}
    for e in range(reference.count):
        lows, highs = [], []
        member = dict(reference.members[e])
        for s, transform in sorted(reference.transforms.items()):
            imp = impressions[s]
            if reading.mode == "hybrid" and s in member:
                xy, theta = imp.points[member[s]], imp.angles[member[s]]
            else:
                xy = transform.inverse().apply_points(t.points[e:e + 1])[0]
                theta = float(np.mod(t.angles[e] - transform.rotation, 2 * np.pi))
            if not coverage(xy[None, :], imp.points, n_min=reading.n_min)[0]:
                continue
            bank = []
            for _, points, angles, active in members[s]:
                bank.append(anchor_descriptors(xy[None, :], np.array([theta]), points[active], angles[active],
                                               imp.quality[active], r0=reading.r0, atom_radius=reading.atom_radius,
                                               presence=reading.presence_of(imp.quality[active]))[0])
            bank = np.array(bank)
            lows.append(np.quantile(bank, 0.1, axis=0, method="linear"))
            highs.append(np.quantile(bank, 0.9, axis=0, method="linear"))
        if lows:
            lower[e], upper[e] = np.min(lows, axis=0), np.max(highs, axis=0)
    return lower, upper


def _envelope_job(job):
    dataset_id, finger, reading = job
    reference, _ = references(dataset_id, reading.matcher)[finger]
    if reference is None:
        return dataset_id, finger, None
    return dataset_id, finger, anchor_envelope(dataset_id, finger, reference, reading)


def add_envelopes(datasets, reading: Reading, pool) -> None:
    """Attach view envelopes at anchors to existing caches (idempotent)."""
    todo = [d for d in datasets if "envelope" not in next(iter(
        v for v in load_cache(d, reading).values() if v.get("failure") is None), {})]
    out: dict = {}
    for dataset_id, finger, envelope in pool.map(_envelope_job, [(d, f, reading) for d in todo for f in FINGERS]):
        out.setdefault(dataset_id, {})[finger] = envelope
    for dataset_id, envelopes in out.items():
        cache = load_cache(dataset_id, reading)
        for finger, envelope in envelopes.items():
            if envelope is not None and cache[finger].get("failure") is None:
                cache[finger]["envelope"] = envelope
        _cache_path(dataset_id, reading).write_bytes(pickle.dumps(cache, protocol=pickle.HIGHEST_PROTOCOL))

"""Every fixed constant of SCTC, grouped by stage.

Each value is fixed a priori (not fitted).  The paper's constants table lists
them with their origin.  Values fitted on data live in ``sctc.model``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class MinutiaParams:
    """Minutia selection (Section IV-A of the paper)."""
    target_dpi: float = 500.0
    min_quality: float = 0.2            # MINDTCT reliability, on the [0, 1] scale
    min_minutiae: int = 8               # fewer selected minutiae -> enrollment failure
    preferred_minutiae: int = 12        # quality floor is relaxed to keep at least this many
    max_minutiae: int = 80
    dedup_radius: float = 3.0           # px at 500 dpi


@dataclass(frozen=True)
class DescriptorParams:
    """Neighbourhood descriptor (Section IV-B)."""
    neighborhood_k: int = 12
    neighborhood_radius: float = 80.0   # R, px
    radial_centers: tuple[float, ...] = (0.125, 0.375, 0.625, 0.875)
    radial_sigma: float = 0.18
    angular_harmonics: tuple[int, ...] = (0, 1, 2)
    orientation_harmonics: tuple[int, ...] = (0, 1)
    atom_radius: float = math.sqrt(10.0)  # s; per-axis displacement s.d. sqrt(2 s^2 / 5) = 2 px

    @property
    def geometry_dim(self) -> int:
        """48 = 2 (real, imaginary) x 4 radial centres x 3 angular x 2 orientation harmonics."""
        return 2 * len(self.radial_centers) * len(self.angular_harmonics) * len(self.orientation_harmonics)


@dataclass(frozen=True)
class MatcherParams:
    """Pose stage and similarity score (Section IV-C)."""
    candidate_count: int = 5
    min_pose_candidates: int = 16
    max_hypotheses: int = 8
    edge_pose_neighbors: int = 8
    edge_pose_min_length: float = 12.0
    edge_pose_max_length: float = 120.0
    edge_pose_length_gate: float = 10.0
    edge_pose_angle_gate: float = math.radians(25.0)
    edge_pose_orientation_gate: float = math.radians(25.0)
    max_edge_pose_proposals: int = 192
    pose_translation_sigma: float = 18.0
    pose_rotation_sigma: float = math.radians(15.0)
    hypothesis_translation_nms: float = 10.0
    hypothesis_rotation_nms: float = math.radians(10.0)
    position_gate: float = 20.0
    orientation_gate: float = math.radians(30.0)
    descriptor_gate: float = 1.35
    position_cost_weight: float = 0.45
    orientation_cost_weight: float = 0.25
    descriptor_cost_weight: float = 0.3
    quality_cost_weight: float = 0.1
    type_cost_weight: float = 0.12
    type_mismatch_similarity: float = 0.7
    unmatched_cost: float = 0.92
    refine_iterations: int = 2
    min_correspondences: int = 4
    node_score_weight: float = 0.65
    edge_score_weight: float = 0.35
    edge_distance_sigma: float = 12.0
    edge_angle_sigma: float = math.radians(20.0)

    def __post_init__(self):
        if not math.isclose(self.node_score_weight + self.edge_score_weight, 1.0, abs_tol=1e-9):
            raise ValueError("node and edge score weights must sum to one")


@dataclass(frozen=True)
class ViewParams:
    """Seventeen synthetic views per impression (Section IV-D; envelope reliability)."""
    deletion_seeds: tuple[int, int, int, int] = (1103, 2207, 3301, 4409)
    jitter_seeds: tuple[int, int, int, int] = (5501, 6607, 7703, 8807)
    deletion_probability_floor: float = 0.04
    deletion_probability_quality_weight: float = 0.28
    jitter_xy_sigma: float = 3.0
    jitter_angle_sigma: float = math.radians(8.0)
    overlap_fraction: float = 0.7
    strain_magnitude: float = 0.04
    lower_quantile: float = 0.1
    upper_quantile: float = 0.9


@dataclass(frozen=True)
class EnrollmentParams:
    """Union reference (Section IV-E)."""
    pair_floor: float = 0.30
    pair_min_matches: int = 4
    edge_floor: float = 0.30
    max_entries: int = 80
    min_entries: int = 12
    dedup_radius: float = 6.0
    dedup_angle: float = math.pi / 6
    track_position_scale: float = 8.0
    track_angle_scale: float = math.radians(15.0)


@dataclass(frozen=True)
class CodeParams:
    """Bits, code and recovery (Sections IV-F to IV-H)."""
    k: int = 16
    schedule: tuple[int, ...] = (0, 4, 8, 16, 32)
    gate: float = 0.47
    min_correspondences: int = 6
    max_symbols_per_entry: int = 4
    bits_per_symbol: int = 8
    budget: int = 255
    min_symbols: int = 48
    pool: int = 256
    retain_threshold: float = 0.5
    confidence_floor: float = 1e-3
    margin_epsilon: float = 1e-3

    def __post_init__(self):
        if not 16 <= self.k <= 64 or 0 not in self.schedule or self.budget > 255 or self.min_symbols <= self.k:
            raise ValueError("invalid code parameters")


MINUTIA = MinutiaParams()
DESCRIPTOR = DescriptorParams()
MATCHER = MatcherParams()
VIEWS = ViewParams()
ENROLLMENT = EnrollmentParams()
CODE = CodeParams()


def constants_table() -> dict:
    """Every fixed constant, for the paper's constants table and result bundles."""
    return {name: asdict(value) for name, value in
            (("minutiae", MINUTIA), ("descriptor", DESCRIPTOR), ("matcher", MATCHER), ("views", VIEWS),
             ("enrollment", ENROLLMENT), ("code", CODE))}

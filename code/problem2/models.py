"""Data models for Problem 2: Location and Dimension Verification."""
from dataclasses import asdict, dataclass, field
import json
from typing import Any

import numpy as np


@dataclass
class CameraCalibration:
    """Calibrated pinhole + Brown-Conrady distortion camera model."""

    calibration_id: str
    width: int
    height: int
    camera_matrix: list[list[float]]
    dist_coeffs: list[float]

    @property
    def K(self) -> np.ndarray:
        return np.array(self.camera_matrix, dtype=np.float64)

    @property
    def D(self) -> np.ndarray:
        return np.array(self.dist_coeffs, dtype=np.float64)

    @classmethod
    def from_json(cls, path: str) -> "CameraCalibration":
        with open(path, encoding="utf-8") as f:
            return cls(**json.load(f))

    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)


@dataclass
class CadPartSpec:
    """Nominal geometry, datum role, visibility, and GD&T tolerances for one part."""

    part_id: int
    name: str
    part_type: str
    shape_kind: str  # "rect", "circle", "annulus", "hex", "slot"
    nominal_center_mm: list[float]  # [x, y, z] in CAD millimetres
    nominal_angle_deg: float = 0.0
    nominal_dims_mm: dict[str, float] = field(default_factory=dict)
    tolerances: dict[str, float] = field(default_factory=dict)
    is_datum: bool = False
    is_visible: bool = True
    spin_symmetric: bool = False


@dataclass
class CadAssemblySpec:
    """3D CAD assembly definition with datum points and per-part tolerances."""

    cad_revision: str
    assembly_name: str
    datum_points_mm: list[list[float]]
    parts: list[CadPartSpec]
    datum_plane_z_mm: float = 0.0

    @classmethod
    def from_json(cls, path: str) -> "CadAssemblySpec":
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        parts = [CadPartSpec(**p) for p in raw["parts"]]
        return cls(
            cad_revision=raw["cad_revision"],
            assembly_name=raw["assembly_name"],
            datum_points_mm=raw["datum_points_mm"],
            parts=parts,
            datum_plane_z_mm=raw.get("datum_plane_z_mm", 0.0),
        )

    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)


@dataclass
class ImageQualityReport:
    """Blur and exposure gate report from the Image Service."""

    passed: bool
    laplacian_var: float
    mean_luma: float
    clipped_low_frac: float
    clipped_high_frac: float
    reasons: list[str] = field(default_factory=list)


@dataclass
class CheckMetric:
    """Single tolerance check result using |d| +/- U vs T."""

    metric: str
    nominal: float
    measured: float
    deviation: float
    uncertainty: float
    tolerance: float
    unit: str
    decision: str  # PASS, FAIL, REVIEW


@dataclass
class PartInspectionResult:
    """Full presence, location, dimension, and decision result for a single part."""

    part_id: int
    name: str
    part_type: str
    is_datum: bool
    presence_status: str
    presence_score: float | None
    overall_decision: str  # PASS, FAIL, REVIEW, NOT_VERIFIED
    measured_center_mm: list[float] | None = None
    location_error_mm: list[float] | None = None  # [dx, dy, dz]
    radial_pos_error_mm: float | None = None
    angle_error_deg: float | None = None
    measured_dims_mm: dict[str, float] = field(default_factory=dict)
    checks: list[dict[str, Any]] = field(default_factory=list)
    reason: str = ""


@dataclass
class InspectionReport:
    """Traceable assembly-level inspection report."""

    cad_revision: str
    assembly_name: str
    calibration_id: str
    image_path: str
    quality: dict[str, Any]
    pose_reproj_error_px: float | None
    mm_per_px: float | None
    summary_counts: dict[str, int]
    parts: list[dict[str, Any]]

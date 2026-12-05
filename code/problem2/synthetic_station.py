"""Calibrated 3D synthetic capture station generator for Problem 2.

Generates:
  data/p2/cad_spec.json
  data/p2/camera_calib.json
  data/p2/nominal_pass.png
  data/p2/defects_mixed.png
  data/p2/blurry_rejected.png

Usage:
  python code/problem2/synthetic_station.py data/p2
"""
import copy
import os
import sys

import cv2
import numpy as np

from .geometry import part_contours_3d_mm, project_3d_to_2d
from .models import CadAssemblySpec, CadPartSpec, CameraCalibration

IMG_W, IMG_H = 1920, 1280


def build_default_calib() -> CameraCalibration:
    return CameraCalibration(
        calibration_id="CAM-STATION-A-2026",
        width=IMG_W,
        height=IMG_H,
        camera_matrix=[
            [2200.0, 0.0, IMG_W / 2.0],
            [0.0, 2200.0, IMG_H / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dist_coeffs=[-0.16, 0.05, 0.0008, -0.0006, 0.0],
    )


def build_default_cad_spec() -> CadAssemblySpec:
    # 4 fixture ArUco fiducial centres on datum plane Z = 0
    datum_pts = [
        [-138.0, -96.0, 0.0],
        [138.0, -96.0, 0.0],
        [138.0, 96.0, 0.0],
        [-138.0, 96.0, 0.0],
    ]
    parts = [
        CadPartSpec(
            part_id=1,
            name="datum_box",
            part_type="box",
            shape_kind="rect",
            nominal_center_mm=[0.0, 0.0, 0.0],
            nominal_angle_deg=0.0,
            nominal_dims_mm={"width_mm": 210.0, "length_mm": 150.0},
            tolerances={"position_mm": 0.5, "width_mm": 0.6, "length_mm": 0.6, "angle_deg": 0.6},
            is_datum=True,
            is_visible=True,
        ),
        CadPartSpec(
            part_id=2,
            name="washer_top_left",
            part_type="washer",
            shape_kind="annulus",
            nominal_center_mm=[-62.0, -38.0, 0.0],
            nominal_dims_mm={"outer_diameter_mm": 24.0, "inner_diameter_mm": 11.0},
            tolerances={"position_mm": 0.5, "outer_diameter_mm": 0.4, "inner_diameter_mm": 0.4},
            is_datum=False,
            is_visible=True,
        ),
        CadPartSpec(
            part_id=3,
            name="bolt_top_right",
            part_type="bolt_head",
            shape_kind="hex",
            nominal_center_mm=[62.0, -38.0, 0.0],
            nominal_angle_deg=12.0,
            nominal_dims_mm={"width_across_flats_mm": 17.0},
            tolerances={"position_mm": 0.5, "width_across_flats_mm": 0.4},
            is_datum=False,
            is_visible=True,
            spin_symmetric=True,
        ),
        CadPartSpec(
            part_id=4,
            name="bolt_bottom_left",
            part_type="bolt_head",
            shape_kind="hex",
            nominal_center_mm=[-62.0, 38.0, 0.0],
            nominal_angle_deg=25.0,
            nominal_dims_mm={"width_across_flats_mm": 17.0},
            tolerances={"position_mm": 0.5, "width_across_flats_mm": 0.4},
            is_datum=False,
            is_visible=True,
            spin_symmetric=True,
        ),
        CadPartSpec(
            part_id=5,
            name="washer_bottom_right",
            part_type="washer",
            shape_kind="annulus",
            nominal_center_mm=[62.0, 38.0, 0.0],
            nominal_dims_mm={"outer_diameter_mm": 24.0, "inner_diameter_mm": 11.0},
            tolerances={"position_mm": 0.5, "outer_diameter_mm": 0.4, "inner_diameter_mm": 0.4},
            is_datum=False,
            is_visible=True,
        ),
        CadPartSpec(
            part_id=6,
            name="bolt_centre",
            part_type="bolt_head",
            shape_kind="hex",
            nominal_center_mm=[0.0, -28.0, 0.0],
            nominal_angle_deg=0.0,
            nominal_dims_mm={"width_across_flats_mm": 19.0},
            tolerances={"position_mm": 0.5, "width_across_flats_mm": 0.4},
            is_datum=False,
            is_visible=True,
            spin_symmetric=True,
        ),
        CadPartSpec(
            part_id=7,
            name="alignment_slot",
            part_type="slot",
            shape_kind="slot",
            nominal_center_mm=[0.0, 34.0, 0.0],
            nominal_angle_deg=0.0,
            nominal_dims_mm={"length_mm": 44.0, "width_mm": 12.0},
            tolerances={"position_mm": 0.5, "length_mm": 0.5, "width_mm": 0.4, "angle_deg": 1.0},
            is_datum=False,
            is_visible=True,
        ),
        CadPartSpec(
            part_id=8,
            name="rear_hidden_nut",
            part_type="nut",
            shape_kind="hex",
            nominal_center_mm=[0.0, 0.0, -45.0],
            nominal_dims_mm={"width_across_flats_mm": 14.0},
            tolerances={"position_mm": 0.5, "width_across_flats_mm": 0.4},
            is_datum=False,
            is_visible=False,
            spin_symmetric=True,
        ),
    ]
    return CadAssemblySpec(
        cad_revision="ASM-4021-REV-C",
        assembly_name="Enclosure_Front_Plate",
        datum_points_mm=datum_pts,
        datum_plane_z_mm=0.0,
        parts=parts,
    )


def _draw_aruco_fixture_markers(
    img: np.ndarray, datum_pts: list[list[float]], K: np.ndarray, rvec: np.ndarray, tvec: np.ndarray
) -> None:
    """Project 4 physical ArUco fiducial tiles (28mm x 28mm) onto the fixture plate."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    half = 14.0
    marker_px = 140
    for mid, (cx, cy, cz) in enumerate(datum_pts):
        tile = cv2.aruco.generateImageMarker(dictionary, mid, marker_px)
        tile_bgr = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
        # Add clean white border around marker for reliable detection
        pad = 20
        bordered = np.full((marker_px + 2 * pad, marker_px + 2 * pad, 3), 235, dtype=np.uint8)
        bordered[pad : pad + marker_px, pad : pad + marker_px] = tile_bgr
        h_b, w_b = bordered.shape[:2]
        src_corners = np.array([[0, 0], [w_b - 1, 0], [w_b - 1, h_b - 1], [0, h_b - 1]], dtype=np.float32)

        full_half = half * (w_b / marker_px)
        dst_3d = np.array(
            [
                [cx - full_half, cy - full_half, cz],
                [cx + full_half, cy - full_half, cz],
                [cx + full_half, cy + full_half, cz],
                [cx - full_half, cy + full_half, cz],
            ],
            dtype=np.float64,
        )
        dst_2d = project_3d_to_2d(dst_3d, K, rvec, tvec).astype(np.float32)
        H_m = cv2.getPerspectiveTransform(src_corners, dst_2d)
        warped = cv2.warpPerspective(bordered, H_m, (img.shape[1], img.shape[0]), flags=cv2.INTER_AREA)
        mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(dst_2d).astype(np.int32), 255)
        img[mask > 0] = warped[mask > 0]


def _render_calibrated_photo(
    spec: CadAssemblySpec,
    calib: CameraCalibration,
    rvec: np.ndarray,
    tvec: np.ndarray,
    overrides: dict[str, dict] | None = None,
    absent_names: set[str] | None = None,
    seed: int = 100,
) -> np.ndarray:
    """Render a realistic perspective + lens-distorted photo from 3D CAD geometry."""
    rng = np.random.default_rng(seed)
    overrides = overrides or {}
    absent_names = absent_names or set()
    K = calib.K
    D = calib.D

    # Render at 2x resolution in undistorted pinhole coordinates for clean sub-pixel edges
    ss = 2
    K_hi = K.copy()
    K_hi[0, :] *= ss
    K_hi[1, :] *= ss
    hi_w, hi_h = IMG_W * ss, IMG_H * ss

    # Fixture workbench background with diffuse neutral tone
    yy, xx = np.mgrid[0:hi_h, 0:hi_w].astype(np.float32)
    bg = np.full((hi_h, hi_w, 3), (170, 174, 178), np.float32)
    bg += (4.0 * np.sin(xx / 60.0) * np.cos(yy / 60.0))[..., None]
    scene = np.clip(bg, 30, 240).astype(np.uint8)

    # Render fixture ArUco markers
    _draw_aruco_fixture_markers(scene, spec.datum_points_mm, K_hi, rvec, tvec)

    # Render parts
    ordered = sorted(
        [p for p in spec.parts if p.is_visible],
        key=lambda p: (0 if p.is_datum else 1, float(p.nominal_center_mm[2])),
    )
    for orig_part in ordered:
        part = copy.deepcopy(orig_part)
        if part.name in overrides:
            ov = overrides[part.name]
            if "shift_mm" in ov:
                part.nominal_center_mm[0] += ov["shift_mm"][0]
                part.nominal_center_mm[1] += ov["shift_mm"][1]
            if "angle_deg" in ov:
                part.nominal_angle_deg = ov["angle_deg"]
            if "dims_mm" in ov:
                part.nominal_dims_mm.update(ov["dims_mm"])

        if part.name in absent_names:
            # Draw small dark threaded hole instead of the missing fastener
            hole_spec = CadPartSpec(
                part_id=part.part_id,
                name=part.name,
                part_type="hole",
                shape_kind="circle",
                nominal_center_mm=part.nominal_center_mm,
                nominal_dims_mm={"outer_diameter_mm": 7.5},
            )
            hole_2d = np.round(project_3d_to_2d(part_contours_3d_mm(hole_spec, 32)[0], K_hi, rvec, tvec)).astype(
                np.int32
            )
            cv2.fillPoly(scene, [hole_2d], (28, 32, 28), lineType=cv2.LINE_AA)
            cv2.polylines(scene, [hole_2d], True, (80, 96, 80), 2, cv2.LINE_AA)
            continue

        loops_2d = [
            np.round(project_3d_to_2d(lp, K_hi, rvec, tvec)).astype(np.int32)
            for lp in part_contours_3d_mm(part, samples_per_edge=64)
        ]

        if part.part_type == "box":
            cv2.fillPoly(scene, [loops_2d[0]], (56, 88, 54), lineType=cv2.LINE_AA)
        elif part.shape_kind == "annulus":
            cv2.fillPoly(scene, [loops_2d[0]], (194, 200, 198), lineType=cv2.LINE_AA)
            cv2.fillPoly(scene, [loops_2d[1]], (32, 42, 32), lineType=cv2.LINE_AA)
        elif part.shape_kind == "hex":
            cv2.fillPoly(scene, [loops_2d[0]], (182, 188, 186), lineType=cv2.LINE_AA)
            # Inner socket chamfer detail (for Problem 1 interior detail check)
            c2 = np.round(
                project_3d_to_2d(np.array([part.nominal_center_mm]), K_hi, rvec, tvec)[0]
            ).astype(int)
            r_in = int(np.ptp(loops_2d[0][:, 0]) * 0.24)
            cv2.circle(scene, tuple(c2), r_in, (120, 128, 124), 3, cv2.LINE_AA)
            cv2.circle(scene, tuple(c2), max(r_in // 2, 4), (78, 84, 82), -1, cv2.LINE_AA)
        elif part.shape_kind == "slot":
            cv2.fillPoly(scene, [loops_2d[0]], (24, 30, 26), lineType=cv2.LINE_AA)

    # Downsample 2x -> 1x with AREA (anti-aliased sub-pixel edges)
    undist_1x = cv2.resize(scene, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)

    # Apply realistic camera lens distortion D using cv2.undistortPoints inverse map
    gy, gx = np.mgrid[0:IMG_H, 0:IMG_W].astype(np.float32)
    dist_pts = np.stack([gx, gy], axis=-1).reshape(-1, 1, 2)
    undist_pts = cv2.undistortPoints(dist_pts, K, D, P=K).reshape(IMG_H, IMG_W, 2)
    distorted = cv2.remap(
        undist_1x,
        undist_pts[..., 0].astype(np.float32),
        undist_pts[..., 1].astype(np.float32),
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    noise = rng.normal(0, 1.5, distorted.shape).astype(np.float32)
    return np.clip(distorted.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def generate_p2_dataset(out_dir: str = "data/p2") -> tuple[str, str, dict[str, str]]:
    os.makedirs(out_dir, exist_ok=True)
    calib = build_default_calib()
    spec = build_default_cad_spec()

    cad_path = os.path.join(out_dir, "cad_spec.json")
    calib_path = os.path.join(out_dir, "camera_calib.json")
    spec.to_json(cad_path)
    calib.to_json(calib_path)

    # Tilted 3D camera pose (~8 deg X, ~-5 deg Y) at 480 mm distance
    rvec = np.array([[0.14], [-0.09], [0.035]], dtype=np.float64)
    tvec = np.array([[6.0], [-4.0], [480.0]], dtype=np.float64)

    nominal_img = _render_calibrated_photo(spec, calib, rvec, tvec, seed=101)
    defects_img = _render_calibrated_photo(
        spec,
        calib,
        rvec,
        tvec,
        overrides={
            # Shifted bolt (+2.2 mm X, -1.0 mm Y -> radial ~2.42 mm vs tol 0.5 mm -> FAIL)
            "bolt_top_right": {"shift_mm": (2.2, -1.0)},
            # Oversized washer OD (+1.6 mm vs tol 0.4 mm -> FAIL)
            "washer_top_left": {"dims_mm": {"outer_diameter_mm": 25.6}},
            # Borderline slot width (+0.38 mm vs tol 0.4 mm, inside uncertainty band -> REVIEW)
            "alignment_slot": {"dims_mm": {"width_mm": 12.38}},
        },
        absent_names={"bolt_bottom_left"},
        seed=102,
    )
    blurry_img = cv2.GaussianBlur(nominal_img, (0, 0), 6.5)

    paths = {
        "nominal_pass": os.path.join(out_dir, "nominal_pass.png"),
        "defects_mixed": os.path.join(out_dir, "defects_mixed.png"),
        "blurry_rejected": os.path.join(out_dir, "blurry_rejected.png"),
    }
    cv2.imwrite(paths["nominal_pass"], nominal_img)
    cv2.imwrite(paths["defects_mixed"], defects_img)
    cv2.imwrite(paths["blurry_rejected"], blurry_img)
    print(f"Generated Problem 2 calibrated dataset in {out_dir}")
    return cad_path, calib_path, paths


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "data/p2"
    generate_p2_dataset(target)

"""Automated end-to-end tests for Problem 1 (Presence) and Problem 2 (Location & Dimension)."""
import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CODE_DIR = os.path.join(ROOT, "code")
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

import detect as p1  # noqa: E402
from cv_display import build_problem1_overview, build_problem2_overview, save_image_to_disk  # noqa: E402
from evaluate import ABSENT as P1_ABSENT  # noqa: E402
from problem2.decision import evaluate_tolerance, rollup_part_decision  # noqa: E402
from problem2.geometry import backproject_2d_to_plane, project_3d_to_2d  # noqa: E402
from problem2.image_service import check_image_quality  # noqa: E402
from problem2.pipeline import run_inspection  # noqa: E402
from problem2.synthetic_station import build_default_calib, generate_p2_dataset  # noqa: E402


def test_ray_plane_backprojection_roundtrip():
    calib = build_default_calib()
    rvec = np.array([[0.18], [-0.12], [0.05]], dtype=np.float64)
    tvec = np.array([[10.0], [-5.0], [450.0]], dtype=np.float64)
    pts_3d = np.array([[-60.0, -30.0, 12.5], [0.0, 0.0, 12.5], [75.0, 42.0, 12.5]], dtype=np.float64)
    uv = project_3d_to_2d(pts_3d, calib.K, rvec, tvec)
    recovered = backproject_2d_to_plane(uv, calib.K, rvec, tvec, plane_z_mm=12.5)
    assert np.allclose(recovered, pts_3d, atol=1e-6)


def test_tolerance_decision_rule():
    # |d| + U <= T -> PASS
    assert evaluate_tolerance("pos", 0.0, 0.25, 0.25, 0.15, 0.50).decision == "PASS"
    # |d| - U > T -> FAIL
    assert evaluate_tolerance("pos", 0.0, 0.70, 0.70, 0.15, 0.50).decision == "FAIL"
    # Otherwise (within uncertainty band around T) -> REVIEW
    assert evaluate_tolerance("pos", 0.0, 0.45, 0.45, 0.15, 0.50).decision == "REVIEW"
    assert rollup_part_decision("ABSENT", True, []) == "FAIL"
    assert rollup_part_decision("NOT_VISIBLE", False, []) == "NOT_VERIFIED"


def test_image_quality_gate():
    sharp = np.zeros((240, 320, 3), dtype=np.uint8)
    sharp[:] = (128, 128, 128)
    cv2.rectangle(sharp, (60, 60), (260, 180), (220, 220, 220), -1)
    cv2.putText(sharp, "CAD", (90, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (30, 30, 30), 3)
    assert check_image_quality(sharp).passed

    blurry = cv2.GaussianBlur(sharp, (0, 0), 8.0)
    q_blur = check_image_quality(blurry)
    assert not q_blur.passed
    assert any("blurry" in r for r in q_blur.reasons)

    dark = np.full((240, 320, 3), 10, dtype=np.uint8)
    assert not check_image_quality(dark).passed


def test_problem1_all_cases(tmp_path):
    data_dir = os.path.join(ROOT, "data")
    assert os.path.isdir(os.path.join(data_dir, "tc1")), "Run code/generate_synthetic_data.py first"
    total = good = 0
    for case, absent in P1_ABSENT.items():
        tc, img = case.split("_", 1)
        out_dir = str(tmp_path / case)
        res = p1.run(
            os.path.join(data_dir, tc, "CAD.png"),
            os.path.join(data_dir, tc, "standin_mask.png"),
            os.path.join(data_dir, tc, "standin_parts.json"),
            os.path.join(data_dir, tc, f"{img}.png"),
            out_dir,
        )
        for p in res:
            if p["status"] == "NOT_VISIBLE":
                continue
            want = "ABSENT" if p["name"] in absent else "PRESENT"
            total += 1
            if p["status"] == want:
                good += 1
    assert total == 56
    assert good == 56


def test_problem2_end_to_end_scenarios(tmp_path):
    p2_data = str(tmp_path / "p2_data")
    cad_path, calib_path, images = generate_p2_dataset(p2_data)

    # 1. Nominal PASS scenario
    rep_pass = run_inspection(cad_path, calib_path, images["nominal_pass"], str(tmp_path / "out_pass"))
    assert rep_pass.quality["passed"] is True
    assert rep_pass.pose_reproj_error_px is not None and rep_pass.pose_reproj_error_px < 0.8
    assert rep_pass.summary_counts == {"PASS": 7, "FAIL": 0, "REVIEW": 0, "NOT_VERIFIED": 1}
    by_name_pass = {p["name"]: p for p in rep_pass.parts}
    assert by_name_pass["rear_hidden_nut"]["overall_decision"] == "NOT_VERIFIED"
    assert abs(by_name_pass["washer_top_left"]["measured_dims_mm"]["outer_diameter_mm"] - 24.0) < 0.2
    assert abs(by_name_pass["washer_top_left"]["measured_dims_mm"]["inner_diameter_mm"] - 11.0) < 0.2
    assert abs(by_name_pass["bolt_top_right"]["measured_dims_mm"]["width_across_flats_mm"] - 17.0) < 0.2

    # 2. Mixed defects scenario (shifted bolt, oversized washer, borderline slot, missing bolt)
    rep_def = run_inspection(cad_path, calib_path, images["defects_mixed"], str(tmp_path / "out_def"))
    by_name_def = {p["name"]: p for p in rep_def.parts}
    # Datum box pose MUST NOT be pulled by misplaced bolt
    assert by_name_def["datum_box"]["overall_decision"] == "PASS"
    assert by_name_def["datum_box"]["radial_pos_error_mm"] < 0.25

    assert by_name_def["bolt_top_right"]["overall_decision"] == "FAIL"
    assert by_name_def["bolt_top_right"]["radial_pos_error_mm"] > 2.0

    assert by_name_def["washer_top_left"]["overall_decision"] == "FAIL"
    assert by_name_def["washer_top_left"]["measured_dims_mm"]["outer_diameter_mm"] > 25.2

    assert by_name_def["bolt_bottom_left"]["presence_status"] == "ABSENT"
    assert by_name_def["bolt_bottom_left"]["overall_decision"] == "FAIL"

    assert by_name_def["alignment_slot"]["overall_decision"] == "REVIEW"
    assert by_name_def["washer_bottom_right"]["overall_decision"] == "PASS"
    assert by_name_def["bolt_centre"]["overall_decision"] == "PASS"
    assert by_name_def["rear_hidden_nut"]["overall_decision"] == "NOT_VERIFIED"

    # 3. Blurry image rejected by Image Service
    rep_blur = run_inspection(cad_path, calib_path, images["blurry_rejected"], str(tmp_path / "out_blur"))
    assert rep_blur.quality["passed"] is False
    assert rep_blur.summary_counts == {"REJECTED_QUALITY": 1}


def test_opencv_disk_output_and_overviews(tmp_path):
    dummy = np.zeros((40, 80, 3), dtype=np.uint8)
    saved = save_image_to_disk(str(tmp_path / "nested" / "out.png"), dummy)
    assert os.path.isfile(saved)
    loaded = cv2.imread(saved)
    assert loaded is not None and loaded.shape == (40, 80, 3)

    out_root = os.path.join(ROOT, "output")
    if os.path.isfile(os.path.join(out_root, "tc1_Real", "summary_side_by_side.png")):
        p1_ov = build_problem1_overview(out_root, str(tmp_path / "p1_ov.png"))
        assert p1_ov is not None and cv2.imread(p1_ov) is not None
    if os.path.isfile(os.path.join(out_root, "p2_nominal_pass", "cad_vs_measured.png")):
        p2_ov = build_problem2_overview(out_root, str(tmp_path / "p2_ov.png"))
        assert p2_ov is not None and cv2.imread(p2_ov) is not None

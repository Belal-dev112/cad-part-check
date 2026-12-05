"""End-to-end Problem 2 inspection pipeline: Location and Dimension Verification."""
import argparse
from dataclasses import asdict
import os

import cv2
import numpy as np

from .decision import evaluate_tolerance, rollup_part_decision
from .geometry import estimate_mm_per_px
from .image_service import check_image_quality, undistort_image
from .measurement import measure_part
from .models import CadAssemblySpec, CameraCalibration, InspectionReport, PartInspectionResult
from .perception import verify_presence
from .pose_renderer import estimate_datum_pose, render_expected_scene
from .report import render_metrology_overlay, save_reports


def run_inspection(
    cad_spec_path: str,
    calib_path: str,
    image_path: str,
    out_dir: str,
    show: bool = False,
) -> InspectionReport:
    """Execute the full Problem 2 calibrated inspection workflow."""
    spec = CadAssemblySpec.from_json(cad_spec_path)
    calib = CameraCalibration.from_json(calib_path)
    raw = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if raw is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    # 1. Image Service: undistort and verify quality (blur & exposure)
    undist, K_new = undistort_image(raw, calib)
    quality = check_image_quality(undist)
    if not quality.passed:
        report = InspectionReport(
            cad_revision=spec.cad_revision,
            assembly_name=spec.assembly_name,
            calibration_id=calib.calibration_id,
            image_path=image_path,
            quality=asdict(quality),
            pose_reproj_error_px=None,
            mm_per_px=None,
            summary_counts={"REJECTED_QUALITY": 1},
            parts=[],
        )
        os.makedirs(out_dir, exist_ok=True)
        save_reports(out_dir, report)
        cv2.imwrite(os.path.join(out_dir, "rejected_quality.png"), undist)
        if show:
            from cv_display import display_cv_image

            display_cv_image(f"Rejected Quality: {os.path.basename(image_path)}", undist)
        print(f"{image_path}: REJECTED by image quality gate -> {', '.join(quality.reasons)}")
        return report

    # 2. Datum-only 6-DoF Pose Estimation (parts under test excluded)
    rvec, tvec, reproj_err_px, pose_info = estimate_datum_pose(undist, K_new, spec)
    h, w = undist.shape[:2]
    mm_per_px = estimate_mm_per_px(
        [0.0, 0.0, spec.datum_plane_z_mm], K_new, rvec, tvec
    )

    # 3. Renderer: project nominal CAD masks, outlines, and render
    cad_render, stencil_mask, _ = render_expected_scene(spec, K_new, rvec, tvec, (w, h))

    # 4. Perception: presence check reusing Problem 1 core
    presence = verify_presence(spec, stencil_mask, undist)

    # 5. Sub-pixel Measurement + Tolerance Decision Engine
    part_results: list[dict] = []
    counts = {"PASS": 0, "FAIL": 0, "REVIEW": 0, "NOT_VERIFIED": 0}

    for part in spec.parts:
        pres = presence[part.part_id]
        p_status = pres["status"]

        if not part.is_visible or p_status == "NOT_VISIBLE":
            r = PartInspectionResult(
                part_id=part.part_id,
                name=part.name,
                part_type=part.part_type,
                is_datum=part.is_datum,
                presence_status=p_status,
                presence_score=pres["score"],
                overall_decision="NOT_VERIFIED",
                reason="hidden in this camera view; plan additional viewpoint",
            )
            counts["NOT_VERIFIED"] += 1
            part_results.append(asdict(r))
            continue

        if p_status == "ABSENT":
            r = PartInspectionResult(
                part_id=part.part_id,
                name=part.name,
                part_type=part.part_type,
                is_datum=part.is_datum,
                presence_status=p_status,
                presence_score=pres["score"],
                overall_decision="FAIL",
                reason=f"part absent ({pres['reason']})",
            )
            counts["FAIL"] += 1
            part_results.append(asdict(r))
            continue

        shift = tuple(pres["shift"] or (0, 0))
        scale = float(pres["scale"] or 1.0)
        meas = measure_part(
            part,
            undist,
            K_new,
            rvec,
            tvec,
            pose_reproj_px=reproj_err_px,
            coarse_shift_px=shift,
            coarse_scale=scale,
        )

        checks = []
        if "position_mm" in part.tolerances:
            tol_pos = float(part.tolerances["position_mm"])
            checks.append(
                evaluate_tolerance(
                    metric="radial_position",
                    nominal=0.0,
                    measured=meas["radial_pos_error_mm"],
                    deviation=meas["radial_pos_error_mm"],
                    uncertainty=meas["uncertainty_pos_mm"],
                    tolerance=tol_pos,
                    unit="mm",
                )
            )
        if "angle_deg" in part.tolerances and not part.spin_symmetric:
            tol_ang = float(part.tolerances["angle_deg"])
            checks.append(
                evaluate_tolerance(
                    metric="angle",
                    nominal=part.nominal_angle_deg,
                    measured=part.nominal_angle_deg + meas["angle_error_deg"],
                    deviation=meas["angle_error_deg"],
                    uncertainty=meas["uncertainty_angle_deg"],
                    tolerance=tol_ang,
                    unit="deg",
                )
            )
        for dim_name, measured_val in meas["measured_dims_mm"].items():
            if dim_name in part.tolerances:
                nom_val = float(part.nominal_dims_mm[dim_name])
                tol_dim = float(part.tolerances[dim_name])
                checks.append(
                    evaluate_tolerance(
                        metric=dim_name,
                        nominal=nom_val,
                        measured=measured_val,
                        deviation=measured_val - nom_val,
                        uncertainty=meas["uncertainty_dim_mm"],
                        tolerance=tol_dim,
                        unit="mm",
                    )
                )

        overall = rollup_part_decision(p_status, part.is_visible, checks)
        counts[overall] += 1
        flagged = [f"{c.metric}={c.decision}" for c in checks if c.decision != "PASS"]
        reason = "all location & dimension tolerances met" if overall == "PASS" else ", ".join(flagged)
        if p_status == "REVIEW" and overall == "REVIEW":
            reason = f"presence borderline ({pres['reason']})" + (f"; {reason}" if flagged else "")

        r = PartInspectionResult(
            part_id=part.part_id,
            name=part.name,
            part_type=part.part_type,
            is_datum=part.is_datum,
            presence_status=p_status,
            presence_score=pres["score"],
            overall_decision=overall,
            measured_center_mm=[round(v, 4) for v in meas["measured_center_mm"]],
            location_error_mm=[round(v, 4) for v in meas["location_error_mm"]],
            radial_pos_error_mm=round(meas["radial_pos_error_mm"], 4),
            angle_error_deg=round(meas["angle_error_deg"], 3),
            measured_dims_mm={k: round(v, 4) for k, v in meas["measured_dims_mm"].items()},
            checks=[asdict(c) for c in checks],
            reason=reason,
        )
        part_results.append(asdict(r))

    report = InspectionReport(
        cad_revision=spec.cad_revision,
        assembly_name=spec.assembly_name,
        calibration_id=calib.calibration_id,
        image_path=image_path,
        quality=asdict(quality),
        pose_reproj_error_px=round(reproj_err_px, 4),
        mm_per_px=round(mm_per_px, 5),
        summary_counts=counts,
        parts=part_results,
    )

    overlay = render_metrology_overlay(
        undist,
        spec,
        part_results,
        K_new,
        rvec,
        tvec,
        title=f"{spec.assembly_name} ({spec.cad_revision}) | reproj={reproj_err_px:.2f}px | {mm_per_px:.3f}mm/px",
    )
    save_reports(out_dir, report, cad_render=cad_render, metrology_overlay=overlay)

    if show:
        from cv_display import display_cv_image

        combined_path = os.path.join(out_dir, "cad_vs_measured.png")
        vis = cv2.imread(combined_path) if os.path.isfile(combined_path) else overlay
        display_cv_image(f"Problem 2 Metrology: {os.path.basename(image_path)}", vis)

    print(
        f"{image_path}: reproj={reproj_err_px:.3f}px ({mm_per_px:.4f} mm/px) | "
        f"PASS={counts['PASS']} FAIL={counts['FAIL']} REVIEW={counts['REVIEW']} NOT_VERIFIED={counts['NOT_VERIFIED']}"
    )
    for p in part_results:
        d_str = "-" if p["radial_pos_error_mm"] is None else f"{p['radial_pos_error_mm']:.3f}mm"
        dims_str = ", ".join(f"{k}={v:.2f}" for k, v in p["measured_dims_mm"].items())
        print(f"  {p['name']:<24} {p['overall_decision']:<12} pos_err={d_str:<9} {dims_str}  ({p['reason']})")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cad-spec", required=True, help="Path to 3D CAD assembly JSON")
    ap.add_argument("--calib", required=True, help="Path to camera calibration JSON")
    ap.add_argument("--image", required=True, help="Path to captured photo")
    ap.add_argument("--out", default="output_p2", help="Output directory")
    ap.add_argument("--show", action="store_true", help="Display output image in an OpenCV window")
    args = ap.parse_args()
    run_inspection(args.cad_spec, args.calib, args.image, args.out, show=args.show)


if __name__ == "__main__":
    main()

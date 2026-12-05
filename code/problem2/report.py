"""Report generation (JSON, CSV) and visual metrology overlays for Problem 2."""
import csv
from dataclasses import asdict
import json
import os

import cv2
import numpy as np

from .geometry import part_contours_3d_mm, project_3d_to_2d
from .models import CadAssemblySpec, CadPartSpec, InspectionReport

DECISION_COLORS = {
    "PASS": (60, 200, 60),
    "FAIL": (40, 40, 235),
    "REVIEW": (0, 190, 255),
    "NOT_VERIFIED": (160, 160, 160),
}


def _draw_header(img: np.ndarray, title: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 52), (24, 24, 24), -1)
    cv2.putText(out, title, (16, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    x = out.shape[1] - 650
    for k, c in DECISION_COLORS.items():
        cv2.rectangle(out, (x, 16), (x + 18, 34), c, -1)
        cv2.putText(out, k, (x + 24, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        x += 160
    return out


def render_metrology_overlay(
    undist_img: np.ndarray,
    spec: CadAssemblySpec,
    part_results: list[dict],
    K: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    title: str = "Location & Dimension Verification",
) -> np.ndarray:
    """Draw nominal outlines (cyan), measured positions/sizes, and PASS/FAIL/REVIEW badges."""
    out = _draw_header(undist_img, title)
    by_id = {r["part_id"]: r for r in part_results}
    placed: list[tuple[int, int, int, int]] = []

    for part in spec.parts:
        res = by_id[part.part_id]
        dec = res["overall_decision"]
        col = DECISION_COLORS[dec]
        if not part.is_visible:
            continue

        # Nominal outline in thin cyan for reference
        for loop in part_contours_3d_mm(part, samples_per_edge=36):
            nom_2d = np.round(project_3d_to_2d(loop, K, rvec, tvec)).astype(np.int32)
            cv2.polylines(out, [nom_2d], True, (220, 200, 60), 1, cv2.LINE_AA)

        # Measured outline if measured
        if res["measured_center_mm"] is not None:
            meas_dims = dict(part.nominal_dims_mm)
            meas_dims.update(res["measured_dims_mm"])
            meas_part = CadPartSpec(
                part_id=part.part_id,
                name=part.name,
                part_type=part.part_type,
                shape_kind=part.shape_kind,
                nominal_center_mm=res["measured_center_mm"],
                nominal_angle_deg=part.nominal_angle_deg + (res["angle_error_deg"] or 0.0),
                nominal_dims_mm=meas_dims,
            )
            loops_m = part_contours_3d_mm(meas_part, samples_per_edge=36)
            for loop in loops_m:
                m_2d = np.round(project_3d_to_2d(loop, K, rvec, tvec)).astype(np.int32)
                cv2.polylines(out, [m_2d], True, col, 3, cv2.LINE_AA)
            nom_c_2d = np.round(
                project_3d_to_2d(np.array([part.nominal_center_mm]), K, rvec, tvec)[0]
            ).astype(int)
            meas_c_2d = np.round(
                project_3d_to_2d(np.array([res["measured_center_mm"]]), K, rvec, tvec)[0]
            ).astype(int)
            if np.linalg.norm(meas_c_2d - nom_c_2d) >= 2.0:
                cv2.arrowedLine(out, tuple(nom_c_2d), tuple(meas_c_2d), col, 2, cv2.LINE_AA, tipLength=0.35)
        else:
            # Absent part: highlight nominal outline in red/amber
            for loop in part_contours_3d_mm(part, samples_per_edge=36):
                nom_2d = np.round(project_3d_to_2d(loop, K, rvec, tvec)).astype(np.int32)
                cv2.polylines(out, [nom_2d], True, col, 3, cv2.LINE_AA)

    # Draw non-overlapping labels
    for part in spec.parts:
        if not part.is_visible:
            continue
        res = by_id[part.part_id]
        dec = res["overall_decision"]
        col = DECISION_COLORS[dec]
        c_2d = project_3d_to_2d(np.array([part.nominal_center_mm]), K, rvec, tvec)[0]
        loops = part_contours_3d_mm(part, samples_per_edge=24)
        poly_2d = project_3d_to_2d(loops[0], K, rvec, tvec)
        y_bot = int(poly_2d[:, 1].max())

        if res["radial_pos_error_mm"] is not None:
            pos_txt = f"d={res['radial_pos_error_mm']:.2f}mm"
        else:
            pos_txt = res["presence_status"]
        dim_parts = []
        for k, v in res["measured_dims_mm"].items():
            short = {"outer_diameter_mm": "OD", "inner_diameter_mm": "ID",
                     "width_across_flats_mm": "WAF", "width_mm": "W", "length_mm": "L"}.get(k, k)
            dim_parts.append(f"{short}={v:.2f}")
        label = f"{part.name} [{dec}] {pos_txt}" + (f" ({', '.join(dim_parts)})" if dim_parts else "")

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        x = int(np.clip(c_2d[0] - tw / 2, 6, out.shape[1] - tw - 6))
        y = int(min(y_bot + th + 10, out.shape[0] - 8))
        if part.is_datum:
            y = int(max(68, y_bot - 10))
        while any(x - 3 < r2 and x + tw + 3 > l and y - th - 4 < btm and y + 5 > top
                  for l, top, r2, btm in placed) and y < out.shape[0] - 20:
            y += th + 10
        placed.append((x - 3, y - th - 4, x + tw + 3, y + 5))
        cv2.rectangle(out, (x - 3, y - th - 4), (x + tw + 3, y + 5), (22, 22, 22), -1)
        cv2.putText(out, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

    return out


def save_reports(
    out_dir: str,
    report: InspectionReport,
    cad_render: np.ndarray | None = None,
    metrology_overlay: np.ndarray | None = None,
) -> None:
    """Write report.json, report.csv, and visual overlay PNGs."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(report), f, indent=2)

    csv_path = os.path.join(out_dir, "report.csv")
    fields = [
        "part_id", "name", "part_type", "is_datum", "presence_status", "overall_decision",
        "dx_mm", "dy_mm", "radial_pos_error_mm", "angle_error_deg",
        "measured_dims_mm", "failed_or_review_checks", "reason",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for p in report.parts:
            loc = p["location_error_mm"] or [None, None, None]
            flagged = [f"{c['metric']}:{c['decision']}" for c in p["checks"] if c["decision"] != "PASS"]
            writer.writerow(
                {
                    "part_id": p["part_id"],
                    "name": p["name"],
                    "part_type": p["part_type"],
                    "is_datum": p["is_datum"],
                    "presence_status": p["presence_status"],
                    "overall_decision": p["overall_decision"],
                    "dx_mm": None if loc[0] is None else round(loc[0], 4),
                    "dy_mm": None if loc[1] is None else round(loc[1], 4),
                    "radial_pos_error_mm": None if p["radial_pos_error_mm"] is None else round(p["radial_pos_error_mm"], 4),
                    "angle_error_deg": None if p["angle_error_deg"] is None else round(p["angle_error_deg"], 3),
                    "measured_dims_mm": json.dumps({k: round(v, 3) for k, v in p["measured_dims_mm"].items()}),
                    "failed_or_review_checks": "; ".join(flagged),
                    "reason": p["reason"],
                }
            )

    if metrology_overlay is not None:
        cv2.imwrite(os.path.join(out_dir, "metrology_overlay.png"), metrology_overlay)
    if cad_render is not None:
        cad_titled = _draw_header(cad_render, f"CAD Nominal ({report.cad_revision})")
        cv2.imwrite(os.path.join(out_dir, "1_cad_nominal.png"), cad_titled)
        if metrology_overlay is not None:
            cv2.imwrite(os.path.join(out_dir, "cad_vs_measured.png"), np.hstack([cad_titled, metrology_overlay]))

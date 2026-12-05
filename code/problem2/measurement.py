"""Sub-pixel edge localization and CAD-space metric fitting for location & dimensions."""
import cv2
import numpy as np

from .geometry import (
    backproject_2d_to_plane,
    estimate_mm_per_px,
    hex_vertices_2d,
    part_contours_3d_mm,
    project_3d_to_2d,
)
from .models import CadPartSpec


def _bilinear_sample(arr: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Bilinearly interpolate 2D float32 image at fractional (xs, ys) coordinates."""
    h, w = arr.shape
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    dx = xs - x0
    dy = ys - y0
    valid = (x0 >= 0) & (x0 < w - 1) & (y0 >= 0) & (y0 < h - 1)
    cx0 = np.clip(x0, 0, w - 2)
    cy0 = np.clip(y0, 0, h - 2)
    v00 = arr[cy0, cx0]
    v10 = arr[cy0, cx0 + 1]
    v01 = arr[cy0 + 1, cx0]
    v11 = arr[cy0 + 1, cx0 + 1]
    vals = (
        v00 * (1 - dx) * (1 - dy)
        + v10 * dx * (1 - dy)
        + v01 * (1 - dx) * dy
        + v11 * dx * dy
    )
    return np.where(valid, vals, 0.0)


def _sample_subpixel_edges(
    gray: np.ndarray,
    nominal_2d: np.ndarray,
    search_px: float,
    step_px: float = 0.5,
    min_grad: float = 12.0,
) -> np.ndarray:
    """Locate sub-pixel edge peaks along outward normals of a closed 2D contour."""
    blur = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    gx = cv2.Scharr(blur, cv2.CV_32F, 1, 0) / 16.0
    gy = cv2.Scharr(blur, cv2.CV_32F, 0, 1) / 16.0
    mag = np.hypot(gx, gy)

    prev_pts = np.roll(nominal_2d, 1, axis=0)
    next_pts = np.roll(nominal_2d, -1, axis=0)
    tang = next_pts - prev_pts
    normals = np.column_stack([-tang[:, 1], tang[:, 0]])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)

    offs = np.arange(-search_px, search_px + 0.5 * step_px, step_px, dtype=np.float64)
    q = nominal_2d[:, None, :] + offs[None, :, None] * normals[:, None, :]
    vals = _bilinear_sample(mag, q[..., 0], q[..., 1])

    best_idx = np.argmax(vals, axis=1)
    best_val = vals[np.arange(len(nominal_2d)), best_idx]
    valid = best_val >= min_grad

    sub_off = offs[best_idx].copy()
    for i in np.nonzero(valid)[0]:
        k = int(best_idx[i])
        if 0 < k < len(offs) - 1:
            g_m, g_0, g_p = vals[i, k - 1], vals[i, k], vals[i, k + 1]
            denom = 2.0 * (g_m - 2.0 * g_0 + g_p)
            if abs(denom) > 1e-6:
                delta = np.clip((g_m - g_p) / denom, -0.5, 0.5) * step_px
                sub_off[i] += delta

    pts = nominal_2d + sub_off[:, None] * normals
    return pts[valid]


def _fit_circle_mm(pts_2d: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Robust algebraic + Gauss-Newton geometric circle fit in CAD mm.

    Returns (center_xy, diameter_mm, rms_residual_mm, inlier_fraction).
    """
    if len(pts_2d) < 12:
        raise ValueError("Not enough edge points for circle fit")
    x, y = pts_2d[:, 0], pts_2d[:, 1]
    A = np.column_stack([x, y, np.ones(len(x))])
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = sol[0] / 2.0, sol[1] / 2.0
    r = float(np.sqrt(max(sol[2] + cx * cx + cy * cy, 1e-6)))

    # MAD outlier rejection + Gauss-Newton geometric refinement
    inliers = pts_2d
    for _ in range(3):
        dists = np.hypot(pts_2d[:, 0] - cx, pts_2d[:, 1] - cy)
        res = np.abs(dists - r)
        mad = float(np.median(res)) * 1.4826
        thresh = max(2.5 * mad, 0.25)
        keep = res <= thresh
        if keep.sum() >= 10:
            inliers = pts_2d[keep]
        for _ in range(6):
            dx = inliers[:, 0] - cx
            dy = inliers[:, 1] - cy
            di = np.maximum(np.hypot(dx, dy), 1e-8)
            r = float(di.mean())
            err = di - r
            J = np.column_stack([-dx / di, -dy / di, -np.ones(len(di))])
            step, *_ = np.linalg.lstsq(J, -err, rcond=None)
            cx += float(step[0])
            cy += float(step[1])
            r += float(step[2])
            if np.linalg.norm(step) < 1e-6:
                break

    final_res = np.abs(np.hypot(inliers[:, 0] - cx, inliers[:, 1] - cy) - r)
    rms = float(np.sqrt(np.mean(final_res ** 2)))
    inlier_frac = float(len(inliers) / len(pts_2d))
    return np.array([cx, cy], dtype=np.float64), 2.0 * r, rms, inlier_frac


def _fit_hex_mm(
    pts_2d: np.ndarray, nominal_angle_deg: float
) -> tuple[np.ndarray, float, float, float]:
    """Fit a regular hexagon (center, width-across-flats, angle, rms residual) in CAD mm."""
    if len(pts_2d) < 18:
        raise ValueError("Not enough edge points for hexagon fit")
    # Normal angles for the 6 flats when vertices are at k*60 + angle_deg
    base_normals_deg = np.arange(6) * 60.0 + 30.0
    c_init = np.median(pts_2d, axis=0)

    def solve_for_angle(ang_deg: float, pts: np.ndarray):
        norm_rad = np.deg2rad(base_normals_deg + ang_deg)
        normals = np.column_stack([np.cos(norm_rad), np.sin(norm_rad)])  # (6, 2)
        # Assign each point to the flat whose normal best matches its radial direction from center
        rel = pts - c_init[None, :]
        rel_n = rel / np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-8)
        edge_idx = np.argmax(rel_n @ normals.T, axis=1)
        n_assigned = normals[edge_idx]
        rhs = np.sum(n_assigned * pts, axis=1)
        A = np.column_stack([n_assigned[:, 0], n_assigned[:, 1], np.ones(len(pts))])
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        res = np.abs(A @ sol - rhs)
        return sol, res, edge_idx

    best = None
    for d_ang in np.linspace(-15.0, 15.0, 61):
        cand_ang = nominal_angle_deg + d_ang
        sol, res, _ = solve_for_angle(cand_ang, pts_2d)
        # Robust trimmed score
        score = float(np.median(res))
        if best is None or score < best[0]:
            best = (score, cand_ang, sol)

    _, best_ang, sol = best
    c_init = sol[:2]
    # Fine angle search + MAD outlier rejection
    for d_ang in np.linspace(-1.0, 1.0, 41):
        cand_ang = best_ang + d_ang
        sol_a, res_a, _ = solve_for_angle(cand_ang, pts_2d)
        mad = float(np.median(res_a)) * 1.4826
        keep = res_a <= max(2.5 * mad, 0.25)
        if keep.sum() >= 15:
            sol_b, res_b, _ = solve_for_angle(cand_ang, pts_2d[keep])
            rms_b = float(np.sqrt(np.mean(res_b ** 2)))
            if best is None or rms_b < best[0]:
                best = (rms_b, cand_ang, sol_b)

    rms, final_ang, sol = best
    cx, cy, r_in = float(sol[0]), float(sol[1]), float(sol[2])
    return np.array([cx, cy], dtype=np.float64), 2.0 * r_in, final_ang, float(rms)


def _fit_rect_mm(
    pts_2d: np.ndarray, nominal_angle_deg: float, expected_w: float, expected_l: float
) -> tuple[np.ndarray, float, float, float, float]:
    """Fit an oriented rectangle (center, width_mm, length_mm, angle_deg, rms) in CAD mm."""
    if len(pts_2d) < 16:
        raise ValueError("Not enough edge points for rectangle fit")
    c_init = np.median(pts_2d, axis=0)

    def solve_for_angle(ang_deg: float, pts: np.ndarray):
        rad = np.deg2rad(ang_deg)
        c, s = np.cos(rad), np.sin(rad)
        n0 = np.array([c, s])
        n1 = np.array([-s, c])
        rel = pts - c_init[None, :]
        u = rel @ n0
        v = rel @ n1
        # Classify point to +/-X (width faces) vs +/-Y (length faces) normalized by aspect ratio
        norm_u = np.abs(u) / max(expected_w / 2.0, 1e-3)
        norm_v = np.abs(v) / max(expected_l / 2.0, 1e-3)
        is_x = norm_u >= norm_v
        A = np.zeros((len(pts), 4), dtype=np.float64)
        rhs = np.zeros(len(pts), dtype=np.float64)
        for i in range(len(pts)):
            if is_x[i]:
                sgn = 1.0 if u[i] >= 0 else -1.0
                n = sgn * n0
                A[i] = [n[0], n[1], 1.0, 0.0]
                rhs[i] = float(n @ pts[i])
            else:
                sgn = 1.0 if v[i] >= 0 else -1.0
                n = sgn * n1
                A[i] = [n[0], n[1], 0.0, 1.0]
                rhs[i] = float(n @ pts[i])
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        res = np.abs(A @ sol - rhs)
        return sol, res

    best = None
    for d_ang in np.linspace(-8.0, 8.0, 33):
        cand_ang = nominal_angle_deg + d_ang
        sol, res = solve_for_angle(cand_ang, pts_2d)
        score = float(np.median(res))
        if best is None or score < best[0]:
            best = (score, cand_ang, sol)

    _, best_ang, sol = best
    c_init = sol[:2]
    best_rms = 1e9
    best_final = (sol, best_ang, 0.0)
    for d_ang in np.linspace(-0.8, 0.8, 33):
        cand_ang = best_ang + d_ang
        sol_a, res_a = solve_for_angle(cand_ang, pts_2d)
        mad = float(np.median(res_a)) * 1.4826
        keep = res_a <= max(2.5 * mad, 0.25)
        if keep.sum() >= 12:
            sol_b, res_b = solve_for_angle(cand_ang, pts_2d[keep])
            rms_b = float(np.sqrt(np.mean(res_b ** 2)))
            if rms_b < best_rms:
                best_rms = rms_b
                best_final = (sol_b, cand_ang, rms_b)

    sol, final_ang, rms = best_final
    cx, cy, hw, hl = float(sol[0]), float(sol[1]), float(sol[2]), float(sol[3])
    return np.array([cx, cy], dtype=np.float64), 2.0 * hw, 2.0 * hl, final_ang, float(rms)


def _fit_slot_mm(
    pts_2d: np.ndarray, nominal_angle_deg: float, expected_l: float, expected_w: float
) -> tuple[np.ndarray, float, float, float, float]:
    """Fit a stadium/rounded-end slot (center, length_mm, width_mm, angle_deg, rms) in CAD mm."""
    if len(pts_2d) < 20:
        raise ValueError("Not enough edge points for slot fit")
    c_init = np.median(pts_2d, axis=0)
    half_straight_est = max(0.0, (expected_l - expected_w) / 2.0)

    def eval_angle(ang_deg: float, pts: np.ndarray):
        rad = np.deg2rad(ang_deg)
        c, s = np.cos(rad), np.sin(rad)
        rot = np.array([[c, s], [-s, c]], dtype=np.float64)
        uv = (pts - c_init[None, :]) @ rot.T
        cu_init = 0.5 * (float(uv[:, 0].min()) + float(uv[:, 0].max()))
        u_rel = uv[:, 0] - cu_init

        # Straight section points vs semicircular end caps
        straight_sel = np.abs(u_rel) <= max(0.85 * half_straight_est, 1.0)
        if straight_sel.sum() < 6:
            straight_sel = np.abs(u_rel) <= 0.3 * (np.ptp(u_rel) + 1e-6)
        top = uv[straight_sel & (uv[:, 1] >= 0), 1]
        bot = uv[straight_sel & (uv[:, 1] < 0), 1]
        if len(top) < 3 or len(bot) < 3:
            return None
        v_top = float(np.median(top))
        v_bot = float(np.median(bot))
        cv = 0.5 * (v_top + v_bot)
        w_mm = v_top - v_bot
        r = 0.5 * w_mm

        # End caps start beyond the straight tangent transition (|u_rel| > half_straight_est)
        right_pts = uv[u_rel > 1.02 * half_straight_est]
        left_pts = uv[u_rel < -1.02 * half_straight_est]
        if len(right_pts) < 4 or len(left_pts) < 4:
            u_min, u_max = float(uv[:, 0].min()), float(uv[:, 0].max())
            cu = 0.5 * (u_min + u_max)
            l_mm = u_max - u_min
            res = np.abs(np.abs(uv[straight_sel, 1] - cv) - r)
            return cu, cv, l_mm, w_mm, float(np.sqrt(np.mean(res ** 2))), rot

        # Keep end-cap points where |v - cv| < 0.92 * r to avoid grazing tangent noise
        r_keep = right_pts[np.abs(right_pts[:, 1] - cv) < 0.92 * r]
        l_keep = left_pts[np.abs(left_pts[:, 1] - cv) < 0.92 * r]
        if len(r_keep) < 3 or len(l_keep) < 3:
            r_keep, l_keep = right_pts, left_pts

        u_r = float(np.median(r_keep[:, 0] - np.sqrt(np.maximum(r * r - (r_keep[:, 1] - cv) ** 2, 0.0))))
        u_l = float(np.median(l_keep[:, 0] + np.sqrt(np.maximum(r * r - (l_keep[:, 1] - cv) ** 2, 0.0))))
        cu = 0.5 * (u_r + u_l)
        l_mm = (u_r - u_l) + w_mm

        res_list = [
            np.abs(np.abs(uv[straight_sel, 1] - cv) - r),
            np.abs(np.hypot(r_keep[:, 0] - u_r, r_keep[:, 1] - cv) - r),
            np.abs(np.hypot(l_keep[:, 0] - u_l, l_keep[:, 1] - cv) - r),
        ]
        res_all = np.concatenate(res_list)
        return cu, cv, l_mm, w_mm, float(np.sqrt(np.mean(res_all ** 2))), rot

    best = None
    for d_ang in np.linspace(-8.0, 8.0, 33):
        out = eval_angle(nominal_angle_deg + d_ang, pts_2d)
        if out is not None:
            if best is None or out[4] < best[0]:
                best = (out[4], nominal_angle_deg + d_ang, out)

    if best is None:
        raise ValueError("Slot fit failed")
    _, best_ang, out = best
    cu, cv, l_mm, w_mm, rms, rot = out
    center_xy = c_init + np.array([cu, cv]) @ rot
    return center_xy, float(l_mm), float(w_mm), float(best_ang), float(rms)


def _wrap_angle_diff(measured_deg: float, nominal_deg: float, period_deg: float = 180.0) -> float:
    diff = (measured_deg - nominal_deg) % period_deg
    if diff > period_deg / 2.0:
        diff -= period_deg
    return float(diff)


def measure_part(
    part: CadPartSpec,
    undist_img: np.ndarray,
    K: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    pose_reproj_px: float,
    coarse_shift_px: tuple[int, int] = (0, 0),
    coarse_scale: float = 1.0,
) -> dict:
    """Measure part location and dimensions in CAD mm using sub-pixel edges + ray-plane back-projection."""
    gray = cv2.cvtColor(undist_img, cv2.COLOR_BGR2GRAY) if undist_img.ndim == 3 else undist_img
    mm_per_px = estimate_mm_per_px(part.nominal_center_mm, K, rvec, tvec)
    plane_z = float(part.nominal_center_mm[2])

    loops_3d = part_contours_3d_mm(part, samples_per_edge=60)
    outer_nom_2d = project_3d_to_2d(loops_3d[0], K, rvec, tvec)
    c_2d = outer_nom_2d.mean(axis=0)
    # Apply coarse scale & shift from Problem 1 detection so search starts near actual part
    outer_init_2d = (outer_nom_2d - c_2d) * coarse_scale + c_2d + np.array(coarse_shift_px, dtype=np.float64)

    # Compute local size in pixels to determine clean search radius
    size_px = max(np.ptp(outer_nom_2d[:, 0]), np.ptp(outer_nom_2d[:, 1]))
    pass1_radius = float(np.clip(0.14 * size_px, 8.0, 22.0))

    # Pass 1: locate outer edge points and back-project to CAD mm
    pts_2d_p1 = _sample_subpixel_edges(gray, outer_init_2d, search_px=pass1_radius, step_px=0.5)
    pts_mm_p1 = backproject_2d_to_plane(pts_2d_p1, K, rvec, tvec, plane_z)[:, :2]

    dims_mm: dict[str, float] = {}
    angle_err_deg = 0.0

    if part.shape_kind in ("circle", "annulus"):
        center_mm, od_mm, rms_mm, _ = _fit_circle_mm(pts_mm_p1)
        # Pass 2 refinement centered at Pass-1 fitted circle with tight 3.5 px window
        nom_copy = CadPartSpec(
            part_id=part.part_id,
            name=part.name,
            part_type=part.part_type,
            shape_kind="circle",
            nominal_center_mm=[float(center_mm[0]), float(center_mm[1]), plane_z],
            nominal_dims_mm={"outer_diameter_mm": od_mm},
        )
        ref_2d = project_3d_to_2d(part_contours_3d_mm(nom_copy, samples_per_edge=60)[0], K, rvec, tvec)
        pts_2d_p2 = _sample_subpixel_edges(gray, ref_2d, search_px=3.5, step_px=0.25)
        if len(pts_2d_p2) >= 20:
            pts_mm_p2 = backproject_2d_to_plane(pts_2d_p2, K, rvec, tvec, plane_z)[:, :2]
            center_mm, od_mm, rms_mm, _ = _fit_circle_mm(pts_mm_p2)
        if "outer_diameter_mm" in part.nominal_dims_mm:
            dims_mm["outer_diameter_mm"] = float(od_mm)
        else:
            dims_mm["diameter_mm"] = float(od_mm)

        # Optional inner diameter measurement for standalone washers (when inner bore is visible)
        if part.shape_kind == "annulus" and "inner_diameter_mm" in part.tolerances:
            inner_nom = CadPartSpec(
                part_id=part.part_id,
                name=part.name,
                part_type=part.part_type,
                shape_kind="circle",
                nominal_center_mm=[float(center_mm[0]), float(center_mm[1]), plane_z],
                nominal_dims_mm={"outer_diameter_mm": part.nominal_dims_mm["inner_diameter_mm"]},
            )
            inner_2d = project_3d_to_2d(part_contours_3d_mm(inner_nom, samples_per_edge=48)[0], K, rvec, tvec)
            pts_in_2d = _sample_subpixel_edges(gray, inner_2d, search_px=4.0, step_px=0.25)
            if len(pts_in_2d) >= 16:
                pts_in_mm = backproject_2d_to_plane(pts_in_2d, K, rvec, tvec, plane_z)[:, :2]
                _, id_mm, id_rms, id_inl = _fit_circle_mm(pts_in_mm)
                if id_inl >= 0.55 and id_rms < 0.35:
                    dims_mm["inner_diameter_mm"] = float(id_mm)

    elif part.shape_kind == "hex":
        center_mm, waf_mm, ang_deg, rms_mm = _fit_hex_mm(pts_mm_p1, part.nominal_angle_deg)
        # Pass 2 refinement
        nom_copy = CadPartSpec(
            part_id=part.part_id,
            name=part.name,
            part_type=part.part_type,
            shape_kind="hex",
            nominal_center_mm=[float(center_mm[0]), float(center_mm[1]), plane_z],
            nominal_angle_deg=ang_deg,
            nominal_dims_mm={"width_across_flats_mm": waf_mm},
        )
        ref_2d = project_3d_to_2d(part_contours_3d_mm(nom_copy, samples_per_edge=48)[0], K, rvec, tvec)
        pts_2d_p2 = _sample_subpixel_edges(gray, ref_2d, search_px=3.5, step_px=0.25)
        if len(pts_2d_p2) >= 24:
            pts_mm_p2 = backproject_2d_to_plane(pts_2d_p2, K, rvec, tvec, plane_z)[:, :2]
            center_mm, waf_mm, ang_deg, rms_mm = _fit_hex_mm(pts_mm_p2, ang_deg)
        dims_mm["width_across_flats_mm"] = float(waf_mm)
        angle_err_deg = 0.0 if part.spin_symmetric else _wrap_angle_diff(ang_deg, part.nominal_angle_deg, 60.0)

    elif part.shape_kind == "rect":
        ew = part.nominal_dims_mm["width_mm"]
        el = part.nominal_dims_mm["length_mm"]
        center_mm, w_mm, l_mm, ang_deg, rms_mm = _fit_rect_mm(pts_mm_p1, part.nominal_angle_deg, ew, el)
        nom_copy = CadPartSpec(
            part_id=part.part_id,
            name=part.name,
            part_type=part.part_type,
            shape_kind="rect",
            nominal_center_mm=[float(center_mm[0]), float(center_mm[1]), plane_z],
            nominal_angle_deg=ang_deg,
            nominal_dims_mm={"width_mm": w_mm, "length_mm": l_mm},
        )
        ref_2d = project_3d_to_2d(part_contours_3d_mm(nom_copy, samples_per_edge=48)[0], K, rvec, tvec)
        pts_2d_p2 = _sample_subpixel_edges(gray, ref_2d, search_px=3.5, step_px=0.25)
        if len(pts_2d_p2) >= 24:
            pts_mm_p2 = backproject_2d_to_plane(pts_2d_p2, K, rvec, tvec, plane_z)[:, :2]
            center_mm, w_mm, l_mm, ang_deg, rms_mm = _fit_rect_mm(pts_mm_p2, ang_deg, w_mm, l_mm)
        dims_mm["width_mm"] = float(w_mm)
        dims_mm["length_mm"] = float(l_mm)
        angle_err_deg = _wrap_angle_diff(ang_deg, part.nominal_angle_deg, 180.0)

    elif part.shape_kind == "slot":
        el = part.nominal_dims_mm["length_mm"]
        ew = part.nominal_dims_mm["width_mm"]
        center_mm, l_mm, w_mm, ang_deg, rms_mm = _fit_slot_mm(pts_mm_p1, part.nominal_angle_deg, el, ew)
        nom_copy = CadPartSpec(
            part_id=part.part_id,
            name=part.name,
            part_type=part.part_type,
            shape_kind="slot",
            nominal_center_mm=[float(center_mm[0]), float(center_mm[1]), plane_z],
            nominal_angle_deg=ang_deg,
            nominal_dims_mm={"length_mm": l_mm, "width_mm": w_mm},
        )
        ref_2d = project_3d_to_2d(part_contours_3d_mm(nom_copy, samples_per_edge=48)[0], K, rvec, tvec)
        pts_2d_p2 = _sample_subpixel_edges(gray, ref_2d, search_px=3.5, step_px=0.25)
        if len(pts_2d_p2) >= 24:
            pts_mm_p2 = backproject_2d_to_plane(pts_2d_p2, K, rvec, tvec, plane_z)[:, :2]
            center_mm, l_mm, w_mm, ang_deg, rms_mm = _fit_slot_mm(pts_mm_p2, ang_deg, l_mm, w_mm)
        dims_mm["length_mm"] = float(l_mm)
        dims_mm["width_mm"] = float(w_mm)
        angle_err_deg = _wrap_angle_diff(ang_deg, part.nominal_angle_deg, 180.0)

    else:
        raise ValueError(f"Unsupported shape_kind: {part.shape_kind}")

    # Combined measurement uncertainty U (mm): pose + subpixel edge fit + resolution floor
    u_pose = pose_reproj_px * mm_per_px
    u_fit = 2.0 * rms_mm
    u_res = 0.75 * mm_per_px
    u_mm = float(np.sqrt(u_pose ** 2 + u_fit ** 2 + u_res ** 2))
    # Diameter / width spans 2 opposite edges -> slight sqrt(2) edge noise factor
    u_dim_mm = float(max(u_mm, 1.15 * u_res))
    u_angle_deg = float(np.rad2deg(np.arctan2(u_mm, max(0.5 * size_px * mm_per_px, 5.0))))

    dx = float(center_mm[0] - part.nominal_center_mm[0])
    dy = float(center_mm[1] - part.nominal_center_mm[1])
    dz = 0.0  # planar intersection at nominal Z plane (Level A station)
    radial_err = float(np.hypot(dx, dy))

    return {
        "measured_center_mm": [float(center_mm[0]), float(center_mm[1]), plane_z],
        "location_error_mm": [dx, dy, dz],
        "radial_pos_error_mm": radial_err,
        "angle_error_deg": float(angle_err_deg),
        "measured_dims_mm": dims_mm,
        "rms_fit_mm": float(rms_mm),
        "uncertainty_pos_mm": u_mm,
        "uncertainty_dim_mm": u_dim_mm,
        "uncertainty_angle_deg": u_angle_deg,
        "mm_per_px": float(mm_per_px),
    }

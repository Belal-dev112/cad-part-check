"""Datum-only camera pose estimation (PnP + edge refinement) and CAD renderer."""
import cv2
import numpy as np

from .geometry import part_contours_3d_mm, project_3d_to_2d
from .models import CadAssemblySpec, CadPartSpec


def _subpixel_edge_along_normals(
    gray: np.ndarray,
    pts_2d: np.ndarray,
    normals_2d: np.ndarray,
    radius: int,
    min_grad: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Locate sub-pixel gradient peaks along local normals around projected 2D points."""
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    gx = cv2.Scharr(blur, cv2.CV_32F, 1, 0) / 16.0
    gy = cv2.Scharr(blur, cv2.CV_32F, 0, 1) / 16.0
    mag = np.hypot(gx, gy)

    offs = np.arange(-radius, radius + 1, dtype=np.float64)
    # Sample coordinates: (N, 2*R+1, 2)
    q = pts_2d[:, None, :] + offs[None, :, None] * normals_2d[:, None, :]
    qx = np.round(q[..., 0]).astype(int)
    qy = np.round(q[..., 1]).astype(int)
    in_bounds = (qx >= 1) & (qx < w - 1) & (qy >= 1) & (qy < h - 1)
    cx = np.clip(qx, 1, w - 2)
    cy = np.clip(qy, 1, h - 2)

    sampled = np.where(in_bounds, mag[cy, cx], 0.0)
    best_idx = np.argmax(sampled, axis=1)
    best_val = sampled[np.arange(len(pts_2d)), best_idx]
    valid = (best_val >= min_grad) & in_bounds[np.arange(len(pts_2d)), best_idx]

    # Parabolic sub-pixel peak interpolation
    sub_off = offs[best_idx].copy()
    for i in np.nonzero(valid)[0]:
        k = int(best_idx[i])
        if 0 < k < len(offs) - 1:
            g_m, g_0, g_p = sampled[i, k - 1], sampled[i, k], sampled[i, k + 1]
            denom = 2.0 * (g_m - 2.0 * g_0 + g_p)
            if abs(denom) > 1e-6:
                delta = np.clip((g_m - g_p) / denom, -0.5, 0.5)
                sub_off[i] += delta

    matched_2d = pts_2d + sub_off[:, None] * normals_2d
    return matched_2d, valid


def _detect_aruco_datums(
    gray: np.ndarray, datum_points_mm: list[list[float]]
) -> tuple[np.ndarray, np.ndarray] | None:
    """Detect DICT_4X4_50 ArUco fiducials mapped by ID to spec.datum_points_mm."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return None

    obj_pts, img_pts = [], []
    for corner, mid in zip(corners, ids.flatten()):
        if 0 <= int(mid) < len(datum_points_mm):
            center_px = corner.reshape(4, 2).mean(axis=0)
            obj_pts.append(datum_points_mm[int(mid)])
            img_pts.append(center_px)
    if len(obj_pts) < 4:
        return None
    return np.array(obj_pts, dtype=np.float64), np.array(img_pts, dtype=np.float64)


def _compute_normals_2d(pts_2d: np.ndarray) -> np.ndarray:
    """Unit outward/transverse normals along a closed 2D contour."""
    prev_pts = np.roll(pts_2d, 1, axis=0)
    next_pts = np.roll(pts_2d, -1, axis=0)
    tang = next_pts - prev_pts
    normals = np.column_stack([-tang[:, 1], tang[:, 0]])
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(norms, 1e-8)


def estimate_datum_pose(
    undist_img: np.ndarray,
    K: np.ndarray,
    spec: CadAssemblySpec,
    refine_edges: bool = True,
) -> tuple[np.ndarray, np.ndarray, float, dict]:
    """Estimate 6-DoF camera pose using DATUM features ONLY (test parts excluded).

    1. Coarse pose via ArUco datum fiducials + solvePnPRansac.
    2. Fine pose refinement via sub-pixel edge alignment on datum parts only.
    """
    gray = cv2.cvtColor(undist_img, cv2.COLOR_BGR2GRAY) if undist_img.ndim == 3 else undist_img
    detected = _detect_aruco_datums(gray, spec.datum_points_mm)
    if detected is None:
        raise RuntimeError(
            "Datum fiducial detection failed: fewer than 4 datum ArUco markers found."
        )

    obj_pts, img_pts = detected
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        obj_pts,
        img_pts,
        K,
        None,
        reprojectionError=4.0,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        raise RuntimeError("Coarse PnP pose estimation failed on datum fiducials.")

    rvec, tvec = cv2.solvePnPRefineLM(obj_pts, img_pts, K, None, rvec, tvec)

    # Fine edge-based refinement strictly on datum parts (e.g. datum box / datum holes)
    datum_parts = [p for p in spec.parts if p.is_datum and p.is_visible]
    fid_proj = project_3d_to_2d(obj_pts, K, rvec, tvec)
    reproj_err = float(np.sqrt(np.mean(np.sum((fid_proj - img_pts) ** 2, axis=1))))
    edge_inliers = 0

    if refine_edges and datum_parts:
        all_3d = []
        for p in datum_parts:
            for loop in part_contours_3d_mm(p, samples_per_edge=36):
                all_3d.append(loop)
        datum_3d = np.vstack(all_3d)
        # Keep anchor weight on fiducials + dense datum edges
        for radius in (6, 4, 2):
            cur_2d = project_3d_to_2d(datum_3d, K, rvec, tvec)
            # Compute per-loop normals safely across concatenated points
            normals = []
            idx = 0
            for loop in all_3d:
                n = len(loop)
                normals.append(_compute_normals_2d(cur_2d[idx : idx + n]))
                idx += n
            normals_2d = np.vstack(normals)
            matched_2d, valid = _subpixel_edge_along_normals(gray, cur_2d, normals_2d, radius=radius)
            if valid.sum() < 20:
                continue
            cand_3d = np.vstack([obj_pts, datum_3d[valid]])
            cand_2d = np.vstack([img_pts, matched_2d[valid]])
            r_new, t_new = cv2.solvePnPRefineLM(cand_3d, cand_2d, K, None, rvec.copy(), tvec.copy())
            fid_new = project_3d_to_2d(obj_pts, K, r_new, t_new)
            fid_err_new = float(np.sqrt(np.mean(np.sum((fid_new - img_pts) ** 2, axis=1))))
            if fid_err_new <= max(reproj_err * 1.5, 1.0):
                rvec, tvec = r_new, t_new
                edge_err = float(
                    np.sqrt(
                        np.mean(
                            np.sum(
                                (project_3d_to_2d(datum_3d[valid], K, rvec, tvec) - matched_2d[valid]) ** 2,
                                axis=1,
                            )
                        )
                    )
                )
                reproj_err = 0.5 * (fid_err_new + edge_err)
                edge_inliers = int(valid.sum())

    info = {
        "fiducials_detected": int(len(obj_pts)),
        "datum_parts_used": [p.name for p in datum_parts],
        "datum_edge_inliers": edge_inliers,
        "pose_reproj_error_px": round(reproj_err, 4),
    }
    return rvec, tvec, reproj_err, info


def render_expected_scene(
    spec: CadAssemblySpec,
    K: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render expected CAD view, per-part stencil mask, and expected edge map at pose (rvec, tvec)."""
    w, h = image_size
    cad_render = np.zeros((h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.int32)
    edges = np.zeros((h, w), dtype=np.uint8)

    # Draw largest/base parts first (lower Z or datum plates) so fasteners sit on top
    palette = {
        "box": (60, 90, 56),
        "plate": (88, 102, 118),
        "washer": (182, 188, 186),
        "bolt_head": (155, 165, 162),
        "nut": (160, 170, 166),
        "slot": (28, 32, 30),
        "hole": (22, 26, 24),
    }
    ordered = sorted(
        [p for p in spec.parts if p.is_visible],
        key=lambda p: (0 if p.is_datum else 1, float(p.nominal_center_mm[2])),
    )
    for part in ordered:
        loops_3d = part_contours_3d_mm(part, samples_per_edge=36)
        loops_2d = [np.round(project_3d_to_2d(lp, K, rvec, tvec)).astype(np.int32) for lp in loops_3d]
        col = palette.get(part.part_type, (140, 150, 160))

        if part.shape_kind == "annulus" and len(loops_2d) == 2:
            cv2.fillPoly(mask, [loops_2d[0]], int(part.part_id))
            cv2.fillPoly(mask, [loops_2d[1]], 0)
            cv2.fillPoly(cad_render, [loops_2d[0]], col)
            cv2.fillPoly(cad_render, [loops_2d[1]], (32, 42, 34))
        else:
            cv2.fillPoly(mask, [loops_2d[0]], int(part.part_id))
            cv2.fillPoly(cad_render, [loops_2d[0]], col)

        for poly in loops_2d:
            cv2.polylines(cad_render, [poly], True, (220, 230, 225), 2, cv2.LINE_AA)
            cv2.polylines(edges, [poly], True, 255, 1)

    return cad_render, mask, edges

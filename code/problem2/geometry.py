"""3D CAD shape primitives, projection, and ray-plane back-projection utilities."""
import cv2
import numpy as np

from .models import CadPartSpec


def _rotate_2d(pts: np.ndarray, angle_deg: float) -> np.ndarray:
    rad = np.deg2rad(angle_deg)
    c, s = np.cos(rad), np.sin(rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return pts @ rot.T


def _sample_polygon_edges(vertices: np.ndarray, samples_per_edge: int) -> np.ndarray:
    """Densify a closed 2D polygon along each straight segment."""
    segs = []
    n = len(vertices)
    for i in range(n):
        a = vertices[i]
        b = vertices[(i + 1) % n]
        ts = np.linspace(0.0, 1.0, samples_per_edge, endpoint=False)[:, None]
        segs.append(a[None, :] * (1.0 - ts) + b[None, :] * ts)
    return np.vstack(segs)


def _circle_pts(radius: float, n_pts: int) -> np.ndarray:
    th = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    return np.column_stack([radius * np.cos(th), radius * np.sin(th)])


def _slot_pts(length_mm: float, width_mm: float, n_arc: int = 32, n_line: int = 24) -> np.ndarray:
    """Stadium / rounded-end slot centered at origin, long axis along X."""
    r = width_mm / 2.0
    half_straight = max(0.0, (length_mm - width_mm) / 2.0)
    a1 = np.linspace(-np.pi / 2, np.pi / 2, n_arc, endpoint=False)
    right_arc = np.column_stack([half_straight + r * np.cos(a1), r * np.sin(a1)])
    top_line = np.column_stack([
        np.linspace(half_straight, -half_straight, n_line, endpoint=False),
        np.full(n_line, r),
    ])
    a2 = np.linspace(np.pi / 2, 3 * np.pi / 2, n_arc, endpoint=False)
    left_arc = np.column_stack([-half_straight + r * np.cos(a2), r * np.sin(a2)])
    bot_line = np.column_stack([
        np.linspace(-half_straight, half_straight, n_line, endpoint=False),
        np.full(n_line, -r),
    ])
    return np.vstack([right_arc, top_line, left_arc, bot_line])


def hex_vertices_2d(waf_mm: float, angle_deg: float = 0.0) -> np.ndarray:
    """Regular hexagon 2D vertices centered at origin for given width-across-flats."""
    r_circum = waf_mm / np.sqrt(3.0)
    angles = np.deg2rad(np.arange(6) * 60.0 + angle_deg)
    return np.column_stack([r_circum * np.cos(angles), r_circum * np.sin(angles)])


def rect_vertices_2d(width_mm: float, length_mm: float, angle_deg: float = 0.0) -> np.ndarray:
    """Rectangle 2D corners centered at origin."""
    hw, hl = width_mm / 2.0, length_mm / 2.0
    corners = np.array([[-hw, -hl], [hw, -hl], [hw, hl], [-hw, hl]], dtype=np.float64)
    return _rotate_2d(corners, angle_deg)


def part_contours_3d_mm(part: CadPartSpec, samples_per_edge: int = 40) -> list[np.ndarray]:
    """Return closed 3D boundary loops (in CAD mm) on the part's nominal Z plane.

    For an annulus (washer), returns [outer_loop, inner_loop].
    """
    cx, cy, cz = [float(v) for v in part.nominal_center_mm]
    dims = part.nominal_dims_mm
    ang = float(part.nominal_angle_deg)
    loops_2d: list[np.ndarray] = []

    if part.shape_kind == "rect":
        corners = rect_vertices_2d(dims["width_mm"], dims["length_mm"], ang)
        loops_2d.append(_sample_polygon_edges(corners, samples_per_edge))
    elif part.shape_kind == "circle":
        d = dims.get("outer_diameter_mm", dims.get("diameter_mm", 10.0))
        loops_2d.append(_circle_pts(d / 2.0, samples_per_edge * 3))
    elif part.shape_kind == "annulus":
        loops_2d.append(_circle_pts(dims["outer_diameter_mm"] / 2.0, samples_per_edge * 3))
        loops_2d.append(_circle_pts(dims["inner_diameter_mm"] / 2.0, samples_per_edge * 2))
    elif part.shape_kind == "hex":
        verts = hex_vertices_2d(dims["width_across_flats_mm"], ang)
        loops_2d.append(_sample_polygon_edges(verts, max(16, samples_per_edge // 2)))
    elif part.shape_kind == "slot":
        pts = _slot_pts(dims["length_mm"], dims["width_mm"])
        loops_2d.append(_rotate_2d(pts, ang))
    else:
        raise ValueError(f"Unsupported shape_kind: {part.shape_kind}")

    out: list[np.ndarray] = []
    for pts2 in loops_2d:
        pts3 = np.column_stack([pts2[:, 0] + cx, pts2[:, 1] + cy, np.full(len(pts2), cz)])
        out.append(pts3)
    return out


def project_3d_to_2d(pts_3d: np.ndarray, K: np.ndarray, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """Project (N, 3) CAD mm points into undistorted 2D pixel coordinates (N, 2)."""
    pts_3d = np.asarray(pts_3d, dtype=np.float64).reshape(-1, 1, 3)
    proj, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, None)
    return proj.reshape(-1, 2)


def backproject_2d_to_plane(
    uv: np.ndarray, K: np.ndarray, rvec: np.ndarray, tvec: np.ndarray, plane_z_mm: float
) -> np.ndarray:
    """Intersect undistorted camera rays through uv (N, 2) with CAD plane Z = plane_z_mm."""
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
    t = np.asarray(tvec, dtype=np.float64).reshape(3)
    cam_origin_cad = -R.T @ t  # (3,)

    K_inv = np.linalg.inv(K)
    hom = np.column_stack([uv, np.ones(len(uv), dtype=np.float64)])  # (N, 3)
    rays_cam = hom @ K_inv.T
    rays_cad = rays_cam @ R  # R.T applied to column vectors == right-multiply by R

    dz = rays_cad[:, 2]
    safe_dz = np.where(np.abs(dz) > 1e-8, dz, 1e-8)
    s = (plane_z_mm - cam_origin_cad[2]) / safe_dz
    return cam_origin_cad[None, :] + s[:, None] * rays_cad


def estimate_mm_per_px(
    center_3d_mm: list[float] | tuple[float, float, float],
    K: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
) -> float:
    """Compute local spatial resolution (mm per pixel) on the part's Z plane."""
    c_uv = project_3d_to_2d(np.array([center_3d_mm], dtype=np.float64), K, rvec, tvec)[0]
    probe_uv = np.array([c_uv, c_uv + [1.0, 0.0], c_uv + [0.0, 1.0]], dtype=np.float64)
    p3 = backproject_2d_to_plane(probe_uv, K, rvec, tvec, float(center_3d_mm[2]))
    dx = float(np.linalg.norm(p3[1] - p3[0]))
    dy = float(np.linalg.norm(p3[2] - p3[0]))
    return 0.5 * (dx + dy)

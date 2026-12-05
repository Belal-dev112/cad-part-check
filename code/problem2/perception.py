"""Presence check & ROI localization reusing Problem 1 primitives."""
import os
import sys

import cv2
import numpy as np

# Allow importing Problem 1's detect.py from code/
_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

import detect as p1  # noqa: E402

from .models import CadAssemblySpec, CadPartSpec


def _score_part_with_search(part_mask: np.ndarray, stack: list[np.ndarray], min_search: int = 22):
    """Score outline presence using Problem 1's oriented-edge matcher with misplacement tolerance."""
    pts, th = p1.outline(part_mask)
    if pts is None:
        return 0.0, (0, 0), 1.0
    h_img, w_img = part_mask.shape
    centre = pts.mean(0)
    size = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))
    search = int(np.clip(max(0.18 * size, min_search), 6, 36))
    best = (-1.0, (0, 0), 1.0)
    bins = p1.to_bins(th)
    for sc in (0.94, 0.97, 1.0, 1.03, 1.06, 1.09):
        p = np.round((pts - centre) * sc + centre).astype(int)
        x0, y0 = p.min(0)
        w, h = p.max(0) - p.min(0) + 1
        X0, Y0, X1, Y1 = x0 - search, y0 - search, x0 + w + search, y0 + h + search
        if X0 < 0 or Y0 < 0 or X1 > w_img or Y1 > h_img:
            continue
        hit = np.zeros((2 * search + 1, 2 * search + 1), np.float32)
        chance = 0.0
        for k in range(p1.N_BINS):
            sel = bins == k
            if not sel.any():
                continue
            t = np.zeros((h, w), np.float32)
            t[p[sel, 1] - y0, p[sel, 0] - x0] = 1
            window = stack[k][Y0:Y1, X0:X1]
            hit += cv2.matchTemplate(window, t, cv2.TM_CCORR)
            chance += window.mean() * t.sum()
        n = len({(a, b) for a, b in p.tolist()})
        hit /= max(n, 1)
        chance = min(chance / max(n, 1), 0.9)
        yy, xx = np.mgrid[-search : search + 1, -search : search + 1]
        penal = hit - 0.04 * np.hypot(xx, yy) / search
        iy, ix = np.unravel_index(np.argmax(penal), penal.shape)
        s = float(np.clip((hit[iy, ix] - chance) / (1.0 - chance), 0.0, 1.0))
        if s > best[0]:
            best = (s, (int(ix - search), int(iy - search)), sc)
    return best


def verify_presence(
    spec: CadAssemblySpec,
    stencil_mask: np.ndarray,
    undist_img: np.ndarray,
) -> dict[int, dict]:
    """Run Problem 1 presence verification on projected CAD masks."""
    gray = cv2.cvtColor(undist_img, cv2.COLOR_BGR2GRAY)
    stack = p1.edge_stack(gray)
    results: list[dict] = []

    for part in spec.parts:
        if not part.is_visible:
            results.append(
                {
                    "part_id": part.part_id,
                    "name": part.name,
                    "value": part.part_id,
                    "pixels": 0,
                    "score": None,
                    "shift": None,
                    "scale": None,
                    "detail_ratio": None,
                    "color_diff": None,
                    "status": "NOT_VISIBLE",
                    "reason": "hidden or occluded in this camera view",
                }
            )
            continue

        pmask = (stencil_mask == part.part_id).astype(np.uint8)
        area = int(pmask.sum())
        thick = 2.0 * float(cv2.distanceTransform(pmask, cv2.DIST_L2, 3).max()) if area else 0.0
        r = {
            "part_id": part.part_id,
            "name": part.name,
            "value": part.part_id,
            "pixels": area,
            "score": None,
            "shift": None,
            "scale": None,
            "detail_ratio": None,
            "color_diff": None,
            "reason": "",
        }
        if area < p1.MIN_PIXELS or thick < p1.MIN_THICKNESS:
            r["status"] = "NOT_VISIBLE"
            r["reason"] = "hidden or too thin to verify in this view"
        else:
            s, shift, sc = _score_part_with_search(pmask, stack)
            r.update(score=round(s, 3), shift=[int(shift[0]), int(shift[1])], scale=sc)
            r["status"] = (
                "PRESENT" if s >= p1.T_PRESENT else "ABSENT" if s < p1.T_ABSENT else "REVIEW"
            )
            r["reason"] = {
                "PRESENT": "outline found",
                "ABSENT": "outline missing",
                "REVIEW": "outline only partly found",
            }[r["status"]]
        results.append(r)

    # Sibling consistency check (catches empty holes or flat painted-over fasteners)
    p1.check_siblings(stencil_mask, results, undist_img)
    return {r["part_id"]: r for r in results}

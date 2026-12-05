"""Generate synthetic test images for Problem 1 matching code/make_standin_masks.py and code/evaluate.py.

Creates:
  data/tc1/{CAD,Real,Test1,Test2,Test3}.png
  data/tc2/{CAD,Real}.png

Usage:
  python code/generate_synthetic_data.py data
"""
import os
import sys

import cv2
import numpy as np

from make_standin_masks import BOX, HEADS, INNER, SIDE, WASHERS

W, H = 2000, 1500


def _draw_textured_background(rng, style="cloth"):
    """Create a realistic cluttered workshop/tabletop background."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if style == "cloth":
        # Woven/patterned mat similar in clutter density to a patterned surface
        base = np.full((H, W, 3), (155, 168, 178), np.float32)
        pat = (
            18.0 * np.sin(xx / 14.0) * np.cos(yy / 14.0)
            + 12.0 * np.sin((xx + yy) / 23.0)
            + 8.0 * np.cos((xx - yy) / 9.0)
        )
        noise = rng.normal(0, 6.0, (H, W)).astype(np.float32)
        bg = base + (pat + noise)[..., None]
        # Subtle lighting gradient across the table
        grad = 1.0 - 0.12 * (xx / W - 0.3) + 0.08 * (yy / H - 0.5)
        bg *= grad[..., None]
        return np.clip(bg, 20, 245).astype(np.uint8)

    # Painted wall / workbench background for tc2
    bg = np.full((H, W, 3), (185, 192, 198), np.float32)
    bg[int(H * 0.72) :, :] = np.array([115, 105, 130], np.float32)
    noise = rng.normal(0, 4.0, (H, W, 1)).astype(np.float32)
    grad = 0.92 + 0.14 * (1.0 - xx / W)
    bg = bg * grad[..., None] + noise
    cv2.line(bg, (0, int(H * 0.72)), (W, int(H * 0.72)), (85, 85, 90), 4)
    return np.clip(bg, 15, 245).astype(np.uint8)


def _draw_tc1_box(img, is_real=False):
    """Draw the green/teal metallic enclosure box and inner features."""
    box_pts = np.array(BOX, np.int32)
    # Outer dark green metallic body
    base_col = (58, 92, 54) if is_real else (52, 82, 48)
    cv2.fillPoly(img, [box_pts], base_col)
    # Top inner cavity (darker inside of open-top box)
    inner_top = np.array(
        [(730, 125), (1275, 114), (1495, 382), (650, 405)], np.int32
    )
    cv2.fillPoly(img, [inner_top], (28, 48, 28))
    # Back inner wall vertical ventilation slots
    for sx in (820, 960, 1100, 1230):
        cv2.rectangle(img, (sx, 170), (sx + 28, 345), (18, 25, 18), -1)
        cv2.rectangle(img, (sx, 170), (sx + 28, 345), (75, 110, 72), 2)
    # Front face seam / bevel lines
    front_face = np.array(
        [(626, 415), (1515, 392), (1405, 1015), (720, 1044)], np.int32
    )
    cv2.polylines(img, [front_face], True, (88, 124, 82), 4, cv2.LINE_AA)
    cv2.polylines(img, [box_pts], True, (95, 130, 88), 3, cv2.LINE_AA)
    # Subtle metallic surface grain
    if is_real:
        h, w = img.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [box_pts], 255)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        sheen = (10.0 * np.sin(xx / 180.0 + yy / 260.0)).astype(np.float32)
        sel = mask > 0
        for c in range(3):
            ch = img[..., c].astype(np.float32)
            ch[sel] += sheen[sel]
            img[..., c] = np.clip(ch, 0, 255).astype(np.uint8)


def _draw_washer(img, center, axes, is_real=False):
    cx, cy = int(center[0]), int(center[1])
    ax, ay = int(axes[0]), int(axes[1])
    # Drop shadow for real photos
    if is_real:
        cv2.ellipse(img, (cx + 4, cy + 5), (ax + 2, ay + 2), 0, 0, 360, (25, 38, 24), -1, cv2.LINE_AA)
    # Metallic silver/steel ring
    cv2.ellipse(img, (cx, cy), (ax, ay), 0, 0, 360, (182, 188, 186), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy), (ax - 5, ay - 5), 0, 0, 360, (152, 160, 158), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy), (ax, ay), 0, 0, 360, (220, 226, 224), 3, cv2.LINE_AA)
    # Inner bore edge
    cv2.ellipse(img, (cx, cy), (int(ax * 0.52), int(ay * 0.52)), 0, 0, 360, (48, 56, 48), 3, cv2.LINE_AA)


def _draw_hex_bolt(img, pts, is_real=False, color_base=(178, 184, 182)):
    poly = np.array(pts, np.int32)
    cx, cy = poly.mean(0).astype(int)
    rx = int(np.ptp(poly[:, 0]) * 0.30)
    ry = int(np.ptp(poly[:, 1]) * 0.30)
    if is_real:
        cv2.fillPoly(img, [poly + np.array([3, 4])], (35, 42, 35))
    cv2.fillPoly(img, [poly], color_base)
    cv2.polylines(img, [poly], True, (228, 234, 232), 3, cv2.LINE_AA)
    # Inner chamfered flange & socket detail (gives high interior gradient energy)
    cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, (125, 132, 130), 3, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy), (max(rx // 2, 6), max(ry // 2, 6)), 0, 0, 360, (82, 88, 86), -1, cv2.LINE_AA)
    cv2.line(img, (cx - rx, cy), (cx + rx, cy), (210, 215, 212), 2, cv2.LINE_AA)


def _draw_empty_hole(img, center, axes):
    """Render an empty mounting hole in the green box when washer + bolt are missing."""
    cx, cy = int(center[0]), int(center[1])
    ax, ay = int(axes[0] * 0.44), int(axes[1] * 0.44)
    cv2.ellipse(img, (cx, cy), (ax + 4, ay + 4), 0, 0, 360, (42, 68, 40), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy), (ax, ay), 0, 0, 360, (18, 24, 18), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy), (ax, ay), 0, 0, 360, (70, 102, 68), 2, cv2.LINE_AA)


def _draw_inner_and_side(img):
    inner = np.array(INNER, np.int32)
    cv2.fillPoly(img, [inner], (165, 174, 170))
    cv2.polylines(img, [inner], True, (215, 222, 218), 2, cv2.LINE_AA)
    side = np.array(SIDE, np.int32)
    cv2.fillPoly(img, [side], (165, 172, 170))
    cv2.polylines(img, [side], True, (210, 216, 214), 2, cv2.LINE_AA)


def _render_tc1_scene(rng, missing_washers=(), missing_heads=(), is_real=False,
                      warp_shift=(0.0, 0.0), rot_deg=0.0, brightness=1.0):
    img = np.zeros((H, W, 3), np.uint8)
    _draw_tc1_box(img, is_real=is_real)

    for loc, (c, a) in WASHERS.items():
        if loc in missing_washers:
            _draw_empty_hole(img, c, a)
        else:
            _draw_washer(img, c, a, is_real=is_real)

    for loc, pts in HEADS.items():
        if loc in missing_heads:
            # Washer may still be present (e.g. Test3): leave dark flat center hole
            if loc not in missing_washers:
                c, a = WASHERS[loc]
                cv2.ellipse(img, c, (int(a[0] * 0.46), int(a[1] * 0.46)), 0, 0, 360,
                            (34, 48, 34), -1, cv2.LINE_AA)
        else:
            _draw_hex_bolt(img, pts, is_real=is_real)

    _draw_inner_and_side(img)

    if not is_real:
        return img

    # Apply mild viewpoint homography (shift + rotation + slight perspective) onto textured background
    bg = _draw_textured_background(rng, style="cloth")
    fg_mask = np.any(img > 0, axis=2).astype(np.uint8) * 255
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), rot_deg, 1.004)
    M[0, 2] += warp_shift[0]
    M[1, 2] += warp_shift[1]
    H_mat = np.vstack([M, [1.5e-6, -1.0e-6, 1.0]])
    warped_fg = cv2.warpPerspective(img, H_mat, (W, H), flags=cv2.INTER_LINEAR)
    warped_m = cv2.warpPerspective(fg_mask, H_mat, (W, H), flags=cv2.INTER_NEAREST) > 0

    out = bg.copy()
    out[warped_m] = warped_fg[warped_m]
    if brightness != 1.0:
        out = np.clip(out.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
    noise = rng.normal(0, 2.5, out.shape).astype(np.float32)
    return np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ Case 2
TC2_BOX = [(290, 210), (1690, 175), (1655, 1295), (345, 1345)]
TC2_PLATE = [(635, 480), (1350, 465), (1335, 1140), (650, 1155)]
TC2_BOLTS = [
    ("top_side_edge", (320, 340), 46),
    ("top_left", (760, 565), 58),
    ("top_right", (1235, 555), 58),
    ("bottom_side_edge", (320, 1160), 44),
    ("bottom_left", (770, 1075), 56),
    ("bottom_right", (1230, 1065), 56),
]


def _hex_pts(cx, cy, r):
    angles = np.deg2rad(np.arange(0, 360, 60) + 15)
    return np.column_stack([cx + r * np.cos(angles), cy + r * np.sin(angles)]).astype(np.int32)


def _render_tc2_cad():
    """Render color-coded CAD matching make_standin_masks.case2 HSV thresholds."""
    img = np.zeros((H, W, 3), np.uint8)
    # Teal box: BGR (120, 128, 35) -> HSV H~92, S~185, V~128
    cv2.fillPoly(img, [np.array(TC2_BOX, np.int32)], (120, 128, 35))
    cv2.polylines(img, [np.array(TC2_BOX, np.int32)], True, (145, 155, 50), 4, cv2.LINE_AA)
    # Pink side cover plate: BGR (90, 45, 145) -> HSV H~166, S~176, V~145
    cv2.fillPoly(img, [np.array(TC2_PLATE, np.int32)], (90, 45, 145))
    cv2.polylines(img, [np.array(TC2_PLATE, np.int32)], True, (115, 65, 175), 4, cv2.LINE_AA)
    # Yellow bolts: BGR (20, 185, 210) -> HSV H~27, S~230, V~210
    for _, (cx, cy), r in TC2_BOLTS:
        pts = _hex_pts(cx, cy, r)
        cv2.fillPoly(img, [pts], (20, 185, 210))
        cv2.polylines(img, [pts], True, (40, 215, 240), 3, cv2.LINE_AA)
    return img


def _render_tc2_real(rng):
    """Render tc2 real photo with top_left and top_right bolts absent (flat empty holes)."""
    fg = np.zeros((H, W, 3), np.uint8)
    # Painted sage-green/grey metal enclosure
    cv2.fillPoly(fg, [np.array(TC2_BOX, np.int32)], (112, 128, 108))
    cv2.polylines(fg, [np.array(TC2_BOX, np.int32)], True, (148, 162, 145), 5, cv2.LINE_AA)
    # Recessed cover plate
    cv2.fillPoly(fg, [np.array(TC2_PLATE, np.int32)], (96, 112, 94))
    cv2.polylines(fg, [np.array(TC2_PLATE, np.int32)], True, (62, 74, 60), 4, cv2.LINE_AA)

    absent = {"top_left", "top_right"}
    for name, (cx, cy), r in TC2_BOLTS:
        if name in absent:
            # Flat painted-over / empty faint hole outline (gives partial edge score ~0.35-0.45,
            # flat interior detail -> caught cleanly as ABSENT by check_siblings)
            cv2.circle(fg, (cx, cy), int(r * 0.42), (82, 96, 80), -1, cv2.LINE_AA)
            cv2.circle(fg, (cx, cy), int(r * 0.44), (72, 85, 70), 2, cv2.LINE_AA)
        else:
            pts = _hex_pts(cx, cy, r)
            _draw_hex_bolt(fg, pts, is_real=True, color_base=(172, 180, 175))

    bg = _draw_textured_background(rng, style="wall")
    fg_mask = np.any(fg > 0, axis=2).astype(np.uint8) * 255
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), -0.7, 1.003)
    M[0, 2] += 10.0
    M[1, 2] -= 7.0
    H_mat = np.vstack([M, [8e-7, 1.2e-6, 1.0]])
    warped_fg = cv2.warpPerspective(fg, H_mat, (W, H), flags=cv2.INTER_LINEAR)
    warped_m = cv2.warpPerspective(fg_mask, H_mat, (W, H), flags=cv2.INTER_NEAREST) > 0
    out = bg.copy()
    out[warped_m] = warped_fg[warped_m]
    noise = rng.normal(0, 2.5, out.shape).astype(np.float32)
    return np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def generate_all(data_dir="data"):
    rng = np.random.default_rng(42)
    tc1_dir = os.path.join(data_dir, "tc1")
    tc2_dir = os.path.join(data_dir, "tc2")
    os.makedirs(tc1_dir, exist_ok=True)
    os.makedirs(tc2_dir, exist_ok=True)

    cv2.imwrite(os.path.join(tc1_dir, "CAD.png"), _render_tc1_scene(rng, is_real=False))
    cv2.imwrite(os.path.join(tc1_dir, "Real.png"),
                _render_tc1_scene(rng, is_real=True, warp_shift=(10.0, -6.0), rot_deg=0.8))
    cv2.imwrite(os.path.join(tc1_dir, "Test1.png"),
                _render_tc1_scene(rng, missing_washers=("top_right",), missing_heads=("top_right",),
                                  is_real=True, warp_shift=(-8.0, 7.0), rot_deg=-0.6))
    cv2.imwrite(os.path.join(tc1_dir, "Test2.png"),
                _render_tc1_scene(rng, is_real=True, warp_shift=(6.0, 9.0), rot_deg=0.4, brightness=0.94))
    cv2.imwrite(os.path.join(tc1_dir, "Test3.png"),
                _render_tc1_scene(rng, missing_heads=("top_left",),
                                  is_real=True, warp_shift=(-5.0, -8.0), rot_deg=-0.5))

    cv2.imwrite(os.path.join(tc2_dir, "CAD.png"), _render_tc2_cad())
    cv2.imwrite(os.path.join(tc2_dir, "Real.png"), _render_tc2_real(rng))
    print(f"Generated synthetic datasets in {tc1_dir} and {tc2_dir}")


if __name__ == "__main__":
    out_root = sys.argv[1] if len(sys.argv) > 1 else "data"
    generate_all(out_root)

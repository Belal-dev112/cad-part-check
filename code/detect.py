"""Part presence / absence check: CAD render + stencil mask + part JSON  vs  real photo.

Pipeline
  1. Register the CAD render to the photo (local oriented-edge matches -> RANSAC homography).
  2. Warp the stencil mask into photo coordinates.
  3. For every part in the JSON, check whether its outline exists in the photo
     (oriented-edge coverage, small shift/scale search, corrected for background clutter).
  4. Compare look-alike parts with each other in the same photo (interior detail and colour),
     which catches empty holes and painted-over parts that still leave some matching edges.
  5. Report PRESENT / ABSENT / REVIEW / NOT_VISIBLE and draw the results on both images.

Usage
  python detect.py --cad CAD.png --mask Mask.bmp --json parts.json --real Real.png --out outdir
"""
import argparse
import csv
import json
import os
import re

import cv2
import numpy as np

WORK_W = 2000          # all processing is done at this width
N_BINS = 8             # edge orientation bins over 0..180 degrees
T_PRESENT = 0.45       # score >= this -> PRESENT
T_ABSENT = 0.30        # score <  this -> ABSENT, in between -> REVIEW
MIN_PIXELS = 150       # fewer visible mask pixels -> NOT_VISIBLE
MIN_THICKNESS = 18     # thinner slivers cannot be verified from this view
T_ANCHOR = 0.50        # siblings scoring this high are trusted as in-photo examples
MIN_DETAIL = 0.60      # interior edge energy relative to trusted siblings (lower = empty hole / flat)
MAX_COLOR_DIFF = 25.0  # Lab distance to trusted siblings (higher = something else is there)

COLORS = {"PRESENT": (60, 200, 60), "ABSENT": (40, 40, 235),
          "REVIEW": (0, 190, 255), "NOT_VISIBLE": (160, 160, 160)}


def load_image(path, flags=cv2.IMREAD_COLOR):
    img = cv2.imread(path, flags)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return img


def load_parts(path):
    with open(path, encoding="utf-8-sig") as f:
        data = json.load(f)
    if isinstance(data, dict):
        vals = list(data.values())
        if vals and all(isinstance(v, (int, float)) for v in vals):
            return [(str(k), int(v)) for k, v in data.items()]
        if vals and all(isinstance(v, str) for v in vals) and all(str(k).isdigit() for k in data.keys()):
            return [(v, int(k)) for k, v in data.items()]
        entries = next((v for v in vals if isinstance(v, list)), vals[0] if vals else [])
    else:
        entries = data
    out = []
    for e in entries:
        name = e.get("Name") or e.get("name") or e.get("PartName") or e.get("part_name")
        val = e.get("StencilValue") if "StencilValue" in e else (
            e.get("stencil_value") if "stencil_value" in e else (
                e.get("PixelValue") if "PixelValue" in e else (
                    e.get("pixel_value") if "pixel_value" in e else e.get("value")
                )
            )
        )
        out.append((str(name), int(val)))
    return out


def load_mask(path, values):
    """Read a stencil mask. For 24/32-bit BMPs pick the channel that best matches the JSON values."""
    m = load_image(path, cv2.IMREAD_UNCHANGED)
    if m.ndim == 3:
        wanted = np.array(values)
        hits = [np.isin(wanted, np.unique(m[..., c])).sum() for c in range(m.shape[2])]
        m = m[..., int(np.argmax(hits))]
    return m


def orientation(gray, sigma):
    g = cv2.GaussianBlur(gray, (0, 0), sigma)
    gx, gy = cv2.Scharr(g, cv2.CV_32F, 1, 0), cv2.Scharr(g, cv2.CV_32F, 0, 1)
    return gx, gy, np.mod(np.arctan2(gy, gx), np.pi)


def to_bins(theta):
    return np.minimum((theta / np.pi * N_BINS).astype(np.int32), N_BINS - 1)


# ---------------------------------------------------------------- outlines
def outline(part):
    """External outline points of a part mask and the expected edge orientation at each."""
    cnts, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts = [c for c in cnts if len(c) >= 20]
    if not cnts:
        return None, None
    pts = np.vstack([c.reshape(-1, 2) for c in cnts])
    filled = np.zeros_like(part, np.float32)
    cv2.drawContours(filled, cnts, -1, 1.0, -1)
    th = orientation(filled, 2.0)[2]
    return pts, th[pts[:, 1], pts[:, 0]]


# ---------------------------------------------------------------- registration
def edge_bins(gray):
    """Thin Canny edges of the photo and the orientation bin of every pixel."""
    g = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    edges = cv2.Canny(cv2.GaussianBlur(g, (0, 0), 1.4), 30, 80) > 0
    return edges, to_bins(orientation(g, 1.4)[2])


def register(mask, values, real_gray):
    """Homography mapping CAD pixels to photo pixels.

    Iterative edge alignment: every CAD outline point searches along its normal for a photo
    edge of the same orientation, then a homography is fitted with RANSAC. The search radius
    shrinks each round. Starts from identity, so CAD and photo viewpoints must be similar.
    Missing parts simply become RANSAC outliers.
    """
    pts, ths = [], []
    for v in values:
        p, t = outline((mask == v).astype(np.uint8))
        if p is not None:
            pts.append(p[::4])
            ths.append(t[::4])
    pts, ths = np.vstack(pts).astype(np.float32), np.concatenate(ths)
    edges, bins = edge_bins(real_gray)
    H_, W_ = real_gray.shape
    H, inliers, total = np.eye(3), 0, 0
    for radius in (30, 24, 18, 12, 9, 7, 5, 5):
        cur = cv2.perspectiveTransform(pts[None], H)[0]
        ahead = cv2.perspectiveTransform((pts + 4 * np.c_[np.cos(ths), np.sin(ths)]).astype(np.float32)[None], H)[0]
        n = ahead - cur
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-6
        want = to_bins(np.mod(np.arctan2(n[:, 1], n[:, 0]), np.pi))
        offs = np.array(sorted(range(-radius, radius + 1), key=abs))   # nearest first
        q = np.round(cur[:, None] + offs[None, :, None] * n[:, None]).astype(int)
        qx, qy = np.clip(q[..., 0], 0, W_ - 1), np.clip(q[..., 1], 0, H_ - 1)
        diff = np.abs(bins[qy, qx] - want[:, None])
        ok = edges[qy, qx] & (np.minimum(diff, N_BINS - diff) <= 1)
        found = ok.any(1)
        if found.sum() < 20:
            break
        t = offs[ok.argmax(1)]
        dst = cur + t[:, None] * n
        new, inl = cv2.findHomography(pts[found], dst[found].astype(np.float32), cv2.RANSAC, 4.0)
        if new is None:
            break
        H, inliers, total = new, int(inl.sum()), int(found.sum())
    return H, inliers, total


# ---------------------------------------------------------------- verification
def edge_stack(gray):
    """One dilated binary edge map per orientation bin (includes neighbouring bins)."""
    g = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    blur = cv2.GaussianBlur(g, (0, 0), 1.4)
    edges = cv2.Canny(blur, 30, 80) > 0
    bins = to_bins(orientation(g, 1.4)[2])
    raw = [(edges & (bins == k)).astype(np.uint8) for k in range(N_BINS)]
    out = []
    for k in range(N_BINS):
        m = raw[k] | raw[(k - 1) % N_BINS] | raw[(k + 1) % N_BINS]
        out.append(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(np.float32))
    return out


def score_part(part, stack):
    """Fraction of the outline found in the photo above the local clutter level, best over shift/scale."""
    pts, th = outline(part)
    if pts is None:
        return 0.0, (0, 0), 1.0
    H_, W_ = part.shape
    centre = pts.mean(0)
    size = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))
    search = int(np.clip(0.12 * size, 6, 22))
    best = (-1.0, (0, 0), 1.0)
    bins = to_bins(th)
    for sc in (0.95, 0.975, 1.0, 1.025, 1.05):
        p = np.round((pts - centre) * sc + centre).astype(int)
        x0, y0 = p.min(0)
        w, h = p.max(0) - p.min(0) + 1
        X0, Y0, X1, Y1 = x0 - search, y0 - search, x0 + w + search, y0 + h + search
        if X0 < 0 or Y0 < 0 or X1 > W_ or Y1 > H_:
            continue
        hit = np.zeros((2 * search + 1, 2 * search + 1), np.float32)
        chance = 0.0
        for k in range(N_BINS):
            sel = bins == k
            if not sel.any():
                continue
            t = np.zeros((h, w), np.float32)
            t[p[sel, 1] - y0, p[sel, 0] - x0] = 1
            window = stack[k][Y0:Y1, X0:X1]
            hit += cv2.matchTemplate(window, t, cv2.TM_CCORR)
            chance += window.mean() * t.sum()
        n = t.size and len({(a, b) for a, b in p.tolist()})
        hit /= max(n, 1)
        chance = min(chance / max(n, 1), 0.9)
        # mild preference for the nominal position so far-away coincidences do not win
        yy, xx = np.mgrid[-search:search + 1, -search:search + 1]
        penal = hit - 0.08 * np.hypot(xx, yy) / search
        iy, ix = np.unravel_index(np.argmax(penal), penal.shape)
        s = float(np.clip((hit[iy, ix] - chance) / (1 - chance), 0, 1))
        if s > best[0]:
            best = (s, (ix - search, iy - search), sc)
    return best


def verify(mask, parts, stack):
    results = []
    for name, value in parts:
        part = (mask == value).astype(np.uint8)
        area = int(part.sum())
        thick = 2 * cv2.distanceTransform(part, cv2.DIST_L2, 3).max() if area else 0
        r = {"name": name, "value": value, "pixels": area, "score": None, "shift": None, "scale": None,
             "detail_ratio": None, "color_diff": None, "reason": ""}
        if area < MIN_PIXELS or thick < MIN_THICKNESS:
            r["status"] = "NOT_VISIBLE"
            r["reason"] = "hidden or too thin to verify in this view"
        else:
            s, shift, sc = score_part(part, stack)
            r.update(score=round(s, 3), shift=[int(shift[0]), int(shift[1])], scale=sc)
            r["status"] = "PRESENT" if s >= T_PRESENT else "ABSENT" if s < T_ABSENT else "REVIEW"
            r["reason"] = {"PRESENT": "outline found", "ABSENT": "outline missing",
                           "REVIEW": "outline only partly found"}[r["status"]]
        results.append(r)
    return results


# ---------------------------------------------------------------- sibling consistency
def family(name):
    """'Large_washer-3' -> 'large_washer', 'bolt_head (top_left)' -> 'bolt_head'."""
    stem = re.sub(r"\s*\(.*\)$", "", name)
    return re.sub(r"([\s_\-.]+\d+)+$", "", stem).lower()


def appearance(part, shift, lab, energy):
    m = cv2.warpAffine(part, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), part.shape[::-1],
                       flags=cv2.INTER_NEAREST)
    sel = cv2.erode(m, np.ones((5, 5), np.uint8)) > 0
    ys, xs = np.nonzero(m)
    return {"lab": np.median(lab[sel], 0), "detail": float(energy[sel].mean()),
            "area": len(xs), "aspect": (np.ptp(xs) + 1) / (np.ptp(ys) + 1)}


def check_siblings(mask, results, real):
    """Identical parts photographed together should look alike. Compare each part with the
    siblings (same family, similar size and shape) whose outline matched strongly."""
    lab = cv2.cvtColor(real, cv2.COLOR_BGR2LAB).astype(np.float32)
    g = cv2.GaussianBlur(cv2.cvtColor(real, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
    energy = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    live = [r for r in results if r["score"] is not None and r["score"] >= T_ABSENT]
    feats = {r["value"]: appearance((mask == r["value"]).astype(np.uint8), r["shift"], lab, energy)
             for r in live}
    for r in live:
        a = feats[r["value"]]
        peers = []
        for o in live:
            b = feats[o["value"]]
            if (o is not r and o["score"] >= T_ANCHOR and family(o["name"]) == family(r["name"])
                    and 0.4 < a["area"] / b["area"] < 2.5 and 0.6 < a["aspect"] / b["aspect"] < 1.67):
                peers.append(o)
        if len(peers) < 2:          # one example cannot tell which of the two is odd
            continue
        peers = sorted(peers, key=lambda o: -o["score"])[:3]
        detail = float(np.median([a["detail"] / (feats[o["value"]]["detail"] + 1e-6) for o in peers]))
        colour = float(np.median([np.linalg.norm(a["lab"] - feats[o["value"]]["lab"]) for o in peers]))
        r.update(detail_ratio=round(detail, 2), color_diff=round(colour, 1))
        if detail < MIN_DETAIL or colour > MAX_COLOR_DIFF:
            r["status"] = "ABSENT"
            r["reason"] = ("region is flat compared with identical parts" if detail < MIN_DETAIL
                           else "colour differs from identical parts")
        else:
            r["status"] = "PRESENT"
            r["reason"] = "outline found and looks like identical parts"


# ---------------------------------------------------------------- drawing
def draw(img, mask, results, only=None, title=""):
    out = img.copy()
    shown = [r for r in results if r["pixels"] and (only is None or r["status"] in only)]
    shown.sort(key=lambda r: -r["pixels"])        # big parts first, small ones on top
    for r in shown:
        part = (mask == r["value"]).astype(np.uint8)
        col = COLORS[r["status"]]
        big = r["pixels"] > 0.03 * mask.size
        alpha = 0.12 if big else 0.45
        sel = part > 0
        out[sel] = (out[sel] * (1 - alpha) + np.array(col) * alpha).astype(np.uint8)
        cnts, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, col, 3, cv2.LINE_AA)
    placed = []
    for r in shown:
        ys, xs = np.nonzero(mask == r["value"])
        big = r["pixels"] > 0.03 * mask.size
        label = r["name"] + ("" if r["score"] is None else f" {r['score']:.2f}")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        x = int(np.clip(np.median(xs) - tw / 2, 4, img.shape[1] - tw - 4))
        y = int(ys.max() - 25 if big else min(ys.max() + th + 8, img.shape[0] - 6))
        while any(x - 3 < r2 and x + tw + 3 > l and y - th - 4 < btm and y + 5 > top
                  for l, top, r2, btm in placed) and y < img.shape[0] - 30:
            y += th + 10                           # move down until it no longer overlaps
        placed.append((x - 3, y - th - 4, x + tw + 3, y + 5))
        cv2.rectangle(out, (x - 3, y - th - 4), (x + tw + 3, y + 5), (25, 25, 25), -1)
        cv2.putText(out, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS[r["status"]], 1, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (out.shape[1], 54), (25, 25, 25), -1)
    cv2.putText(out, title, (16, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    x = out.shape[1] - 640
    for k, c in COLORS.items():
        cv2.rectangle(out, (x, 18), (x + 18, 36), c, -1)
        cv2.putText(out, k, (x + 24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        x += 158
    return out


def run(cad_path, mask_path, json_path, real_path, out_dir, show=False):
    cad, real = load_image(cad_path), load_image(real_path)
    parts = load_parts(json_path)
    mask = load_mask(mask_path, [v for _, v in parts])
    size = (WORK_W, round(WORK_W * cad.shape[0] / cad.shape[1]))
    cad = cv2.resize(cad, size, interpolation=cv2.INTER_AREA)
    real = cv2.resize(real, size, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    cg, rg = cv2.cvtColor(cad, cv2.COLOR_BGR2GRAY), cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)

    H, inliers, total = register(mask, [v for _, v in parts], rg)
    warped = cv2.warpPerspective(mask, H, size, flags=cv2.INTER_NEAREST)
    results = verify(warped, parts, edge_stack(rg))
    check_siblings(warped, results, real)

    os.makedirs(out_dir, exist_ok=True)
    status = {r["value"]: r for r in results}
    cad_results = [dict(status[v], pixels=int((mask == v).sum())) for _, v in parts]
    present_img = draw(real, warped, results, {"PRESENT"}, "Real image: parts PRESENT")
    absent_img = draw(real, warped, results, {"ABSENT", "REVIEW"}, "Real image: parts ABSENT / REVIEW")
    cad_img = draw(cad, mask, cad_results, None, "CAD image: status of every visible part")
    side_by_side = np.hstack([
        cad_img,
        draw(real, warped, results, {"PRESENT", "ABSENT", "REVIEW"}, "Real image: present and absent"),
    ])
    cv2.imwrite(f"{out_dir}/1_present_real.png", present_img)
    cv2.imwrite(f"{out_dir}/2_absent_real.png", absent_img)
    cv2.imwrite(f"{out_dir}/3_status_cad.png", cad_img)
    cv2.imwrite(f"{out_dir}/summary_side_by_side.png", side_by_side)
    with open(f"{out_dir}/report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "value", "status", "reason", "score", "detail_ratio", "color_diff",
                                          "pixels", "shift", "scale"])
        w.writeheader()
        w.writerows(results)
    with open(f"{out_dir}/report.json", "w") as f:
        json.dump({"alignment_inliers": inliers, "alignment_matches": total,
                   "homography": H.tolist(), "parts": results}, f, indent=2)
    print(f"{real_path}: alignment {inliers}/{total} inliers")
    for r in results:
        print(f"  {r['name']:<28} {r['status']:<12} score={r['score']} "
              f"detail={r['detail_ratio']} colour={r['color_diff']}  {r['reason']}")
    if show:
        from cv_display import display_cv_image

        display_cv_image(f"CAD Part Check: {os.path.basename(real_path)}", side_by_side)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("cad", "mask", "json", "real"):
        ap.add_argument(f"--{a}", required=True)
    ap.add_argument("--out", default="output")
    ap.add_argument("--show", action="store_true", help="Display output image in an OpenCV window")
    args = ap.parse_args()
    run(args.cad, args.mask, args.json, args.real, args.out, show=args.show)

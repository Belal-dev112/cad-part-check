"""OpenCV output disk writer, overview compositor, and interactive cv2.imshow viewer.

Usage:
  python code/cv_display.py output/tc1_Test1/summary_side_by_side.png
  python code/cv_display.py --compose-all output
"""
import argparse
import os

import cv2
import numpy as np


def save_image_to_disk(path: str, img: np.ndarray) -> str:
    """Write an OpenCV BGR image directly to disk, creating parent directories if needed."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    ok = cv2.imwrite(path, img)
    if not ok:
        raise IOError(f"cv2.imwrite failed for: {path}")
    return path


def display_cv_image(title: str, img: np.ndarray, max_width: int = 1600, wait_ms: int = 0) -> None:
    """Display an image using OpenCV's cv2.imshow GUI window (press any key or close to continue)."""
    if img is None:
        return
    h, w = img.shape[:2]
    view = img
    if w > max_width:
        scale = max_width / float(w)
        view = cv2.resize(img, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.imshow(title, view)
    cv2.waitKey(wait_ms)
    cv2.destroyWindow(title)


def build_problem1_overview(output_dir: str = "output", out_path: str | None = None) -> str | None:
    """Stack all Problem 1 side-by-side results with section headers and write directly to disk via cv2.imwrite."""
    sections = [
        ("tc1_Real", "Case 1: Real image"),
        ("tc1_Test1", "Case 1: Test1 (top-right absent)"),
        ("tc1_Test2", "Case 1: Test2 (all present)"),
        ("tc1_Test3", "Case 1: Test3 (top-left bolt absent)"),
        ("tc2_Real", "Case 2: Real image (top cover bolts absent)"),
    ]
    blocks = []
    target_w = None
    for folder, label in sections:
        p = os.path.join(output_dir, folder, "summary_side_by_side.png")
        if not os.path.isfile(p):
            continue
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            continue
        if target_w is None:
            target_w = img.shape[1]
        elif img.shape[1] != target_w:
            new_h = max(1, int(round(img.shape[0] * target_w / img.shape[1])))
            img = cv2.resize(img, (target_w, new_h), interpolation=cv2.INTER_AREA)
        banner = np.full((56, target_w, 3), (240, 242, 245), dtype=np.uint8)
        cv2.putText(banner, label, (18, 39), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 24, 30), 2, cv2.LINE_AA)
        blocks.extend([banner, img])

    if not blocks:
        return None
    combined = np.vstack(blocks)
    dest = out_path or os.path.join(output_dir, "Output_screenshot.png")
    return save_image_to_disk(dest, combined)


def build_problem2_overview(output_dir: str = "output", out_path: str | None = None) -> str | None:
    """Stack Problem 2 visual results with section headers and write directly to disk via cv2.imwrite."""
    sections = [
        ("p2_nominal_pass", "Problem 2: Nominal Assembly (PASS)", "cad_vs_measured.png"),
        ("p2_defects_mixed", "Problem 2: Mixed Defects (Shift / Oversize / Missing / Review)", "cad_vs_measured.png"),
        ("p2_blurry_rejected", "Problem 2: Blurry Capture (Quality Gate Rejected)", "rejected_quality.png"),
    ]
    blocks = []
    target_w = None
    for folder, label, fname in sections:
        p = os.path.join(output_dir, folder, fname)
        if not os.path.isfile(p):
            continue
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            continue
        if target_w is None:
            target_w = img.shape[1]
        elif img.shape[1] != target_w:
            new_h = max(1, int(round(img.shape[0] * target_w / img.shape[1])))
            img = cv2.resize(img, (target_w, new_h), interpolation=cv2.INTER_AREA)
        banner = np.full((56, target_w, 3), (240, 242, 245), dtype=np.uint8)
        cv2.putText(banner, label, (18, 39), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 24, 30), 2, cv2.LINE_AA)
        blocks.extend([banner, img])

    if not blocks:
        return None
    combined = np.vstack(blocks)
    dest = out_path or os.path.join(output_dir, "p2_overview.png")
    return save_image_to_disk(dest, combined)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", help="Image paths to display with cv2.imshow")
    ap.add_argument("--compose-all", metavar="OUT_DIR", help="Compose Problem 1 & 2 overview images directly to disk")
    ap.add_argument("--show", action="store_true", help="Display composed overview images with cv2.imshow")
    args = ap.parse_args()

    if args.compose_all:
        p1 = build_problem1_overview(args.compose_all)
        p2 = build_problem2_overview(args.compose_all)
        if p1:
            print(f"Saved Problem 1 overview to {p1}")
            if args.show:
                display_cv_image("Problem 1 Overview", cv2.imread(p1))
        if p2:
            print(f"Saved Problem 2 overview to {p2}")
            if args.show:
                display_cv_image("Problem 2 Overview", cv2.imread(p2))

    for path in args.images:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        display_cv_image(os.path.basename(path), img)


if __name__ == "__main__":
    main()

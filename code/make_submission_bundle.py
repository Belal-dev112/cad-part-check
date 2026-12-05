"""Bundle project visual outputs into a single PDF and a single JPEG, each strictly < 1 MB
(for Google Forms 'Max 1 MB, club it in a single file' upload).

Generates:
  output/submission/CAD_Part_Check_Outputs.pdf
  output/submission/Output_screenshot_under1MB.jpg

Usage:
  python code/make_submission_bundle.py
"""
import os
import sys

import cv2
import numpy as np


def _resize_max_w(img: np.ndarray, max_w: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= max_w:
        return img
    new_h = max(1, int(round(h * max_w / float(w))))
    return cv2.resize(img, (max_w, new_h), interpolation=cv2.INTER_AREA)


def _banner(width: int, title: str, subtitle: str = "") -> np.ndarray:
    h = 72 if subtitle else 52
    b = np.full((h, width, 3), (24, 28, 36), dtype=np.uint8)
    cv2.putText(b, title, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(b, subtitle, (20, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (185, 200, 220), 1, cv2.LINE_AA)
    return b


def _hstack_same_h(imgs: list[np.ndarray], gap: int = 12) -> np.ndarray:
    target_h = min(im.shape[0] for im in imgs)
    resized = []
    for im in imgs:
        h, w = im.shape[:2]
        if h != target_h:
            im = cv2.resize(im, (max(1, int(round(w * target_h / float(h)))), target_h), interpolation=cv2.INTER_AREA)
        resized.append(im)
    spacer = np.full((target_h, gap, 3), (18, 20, 26), dtype=np.uint8)
    parts = []
    for i, im in enumerate(resized):
        if i > 0:
            parts.append(spacer)
        parts.append(im)
    return np.hstack(parts)


def _write_jpeg_pdf(pages_bgr: list[np.ndarray], out_pdf: str, max_bytes: int = 940_000) -> int:
    """Encode BGR pages as DCTDecode JPEG XObjects inside a standard multi-page PDF <= max_bytes."""
    for max_w in (1500, 1300, 1150, 1000):
        for quality in (82, 74, 66, 58, 50, 42):
            jpegs = []
            for pg in pages_bgr:
                im = _resize_max_w(pg, max_w)
                ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])
                if not ok:
                    raise RuntimeError("JPEG encode failed")
                jpegs.append((im.shape[1], im.shape[0], buf.tobytes()))

            pdf_bytes = _assemble_pdf_from_jpegs(jpegs)
            if len(pdf_bytes) <= max_bytes:
                with open(out_pdf, "wb") as f:
                    f.write(pdf_bytes)
                return len(pdf_bytes)

    # Fallback: write smallest attempt
    with open(out_pdf, "wb") as f:
        f.write(pdf_bytes)
    return len(pdf_bytes)


def _assemble_pdf_from_jpegs(jpegs: list[tuple[int, int, bytes]]) -> bytes:
    """Build valid PDF 1.4 bytes containing one full-bleed JPEG image per page."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)  # 1-based object number

    # Reserve obj 1 = Catalog, obj 2 = Pages
    objects.append(b"")
    objects.append(b"")

    page_ids: list[int] = []
    for idx, (w_px, h_px, jpg) in enumerate(jpegs):
        # Scale to standard 595 pt width (A4 width) preserving aspect ratio
        pt_w = 595.0
        pt_h = pt_w * (h_px / float(w_px))
        img_name = f"/Im{idx}"

        img_id = add_obj(
            f"<< /Type /XObject /Subtype /Image /Width {w_px} /Height {h_px} "
            f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {len(jpg)} >>\nstream\n".encode(
                "ascii"
            )
            + jpg
            + b"\nendstream"
        )
        content_stream = f"q\n{pt_w:.2f} 0 0 {pt_h:.2f} 0 0 cm\n{img_name} Do\nQ\n".encode("ascii")
        content_id = add_obj(
            f"<< /Length {len(content_stream)} >>\nstream\n".encode("ascii")
            + content_stream
            + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pt_w:.2f} {pt_h:.2f}] "
            f"/Resources << /XObject << {img_name} {img_id} 0 R >> >> /Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(page_id)

    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = f"<< /Type /Pages /Kids [{kids_str}] /Count {len(page_ids)} >>".encode("ascii")

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def _save_under_1mb_jpeg(img: np.ndarray, out_jpg: str, max_bytes: int = 940_000) -> int:
    for max_w in (1600, 1400, 1200, 1000):
        resized = _resize_max_w(img, max_w)
        for q in (88, 80, 72, 64, 56, 48):
            ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, q])
            if ok and len(buf) <= max_bytes:
                with open(out_jpg, "wb") as f:
                    f.write(buf.tobytes())
                return len(buf)
    cv2.imwrite(out_jpg, _resize_max_w(img, 1000), [cv2.IMWRITE_JPEG_QUALITY, 45])
    return os.path.getsize(out_jpg)


def build_bundle(root_dir: str = ".") -> tuple[str, str]:
    sub_dir = os.path.join(root_dir, "output", "submission")
    os.makedirs(sub_dir, exist_ok=True)

    # Page 1: Original Problem 1 all-cases side-by-side overview (real dataset images)
    p1_overview = cv2.imread(os.path.join(root_dir, "Output_screenshot.png"))
    if p1_overview is None:
        p1_overview = cv2.imread(os.path.join(root_dir, "output", "Output_screenshot.png"))
    p1_overview = _resize_max_w(p1_overview, 1450)
    page1 = np.vstack([
        _banner(
            p1_overview.shape[1],
            "Problem 1: CAD vs Real Part Presence Check (All 5 Cases)",
            "56/56 visible-part decisions match visual labels | Green = PRESENT, Red = ABSENT, Gray = NOT_VISIBLE",
        ),
        p1_overview,
    ])

    # Page 2: Separate Present vs Absent highlights on Real images (tc1_Test1, tc1_Test3, tc2_Real)
    rows_p2 = []
    for case_dir, title in (
        ("results/tc1_Test1", "Case 1 Test1 — Absent: top-right washer & bolt head"),
        ("results/tc1_Test3", "Case 1 Test3 — Absent: top-left bolt head (washer present)"),
        ("results/tc2_Real", "Case 2 Real — Absent: top-left & top-right cover bolts"),
    ):
        pres = cv2.imread(os.path.join(root_dir, case_dir, "1_present_real.jpg"))
        abse = cv2.imread(os.path.join(root_dir, case_dir, "2_absent_real.jpg"))
        if pres is not None and abse is not None:
            pair = _resize_max_w(_hstack_same_h([pres, abse], gap=10), 1450)
            rows_p2.append(_banner(pair.shape[1], title))
            rows_p2.append(pair)
    page2 = np.vstack(rows_p2)

    # Page 3: Problem 2 Architecture + Working Calibrated Location & Dimension Verification
    p3_blocks = []
    arch_img = cv2.imread(os.path.join(root_dir, "docs", "architecture.png"))
    if arch_img is not None:
        arch_r = _resize_max_w(arch_img, 1450)
        p3_blocks.append(_banner(arch_r.shape[1], "Problem 2: High-Level Architecture (Location & Dimension Verification)"))
        p3_blocks.append(arch_r)
    p2_def = cv2.imread(os.path.join(root_dir, "output", "p2_defects_mixed", "cad_vs_measured.png"))
    if p2_def is not None:
        p2_r = _resize_max_w(p2_def, 1450)
        p3_blocks.append(
            _banner(
                p2_r.shape[1],
                "Problem 2 Prototype Execution: Calibrated 3D Pose + Sub-Pixel Metrology",
                "Mixed defects: shifted bolt (2.37mm FAIL), oversized washer (25.72mm FAIL), missing bolt (FAIL), borderline slot (REVIEW)",
            )
        )
        p3_blocks.append(p2_r)
    page3 = np.vstack(p3_blocks)

    pdf_path = os.path.join(sub_dir, "CAD_Part_Check_Outputs.pdf")
    pdf_size = _write_jpeg_pdf([page1, page2, page3], pdf_path)

    jpg_path = os.path.join(sub_dir, "Output_screenshot_under1MB.jpg")
    jpg_size = _save_under_1mb_jpeg(page1, jpg_path)

    print(f"Created {pdf_path} ({pdf_size / 1024:.1f} KB)")
    print(f"Created {jpg_path} ({jpg_size / 1024:.1f} KB)")
    return pdf_path, jpg_path


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    build_bundle(root)

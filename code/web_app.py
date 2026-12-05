"""FastAPI backend for Problem 1 (Part Presence) and Problem 2 (Location & Dimension Verification).

Run:
  python code/web_app.py
"""
from dataclasses import asdict
import json
import os
import shutil
import sys
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_CODE_DIR, ".."))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

import detect as p1  # noqa: E402
from problem2.pipeline import run_inspection  # noqa: E402

WEB_DIR = os.path.join(_ROOT_DIR, "web")
DATA_DIR = os.path.join(_ROOT_DIR, "data")
RUNS_DIR = os.path.join(_ROOT_DIR, "output", "web_runs")

os.makedirs(RUNS_DIR, exist_ok=True)

P1_PRESETS = {
    "tc1_Real": ("Case 1 — Real (All Present)", "tc1", "Real.png"),
    "tc1_Test1": ("Case 1 — Test 1 (Top-Right Washer & Bolt Missing)", "tc1", "Test1.png"),
    "tc1_Test2": ("Case 1 — Test 2 (All Present, Dimmer Lighting)", "tc1", "Test2.png"),
    "tc1_Test3": ("Case 1 — Test 3 (Top-Left Bolt Head Missing)", "tc1", "Test3.png"),
    "tc2_Real": ("Case 2 — Real (Top Cover Bolts Missing)", "tc2", "Real.png"),
}

P2_PRESETS = {
    "nominal_pass": ("Nominal Assembly (All Visible PASS)", "nominal_pass.png"),
    "defects_mixed": ("Mixed Defects (Shift + Oversize + Missing + Borderline)", "defects_mixed.png"),
    "blurry_rejected": ("Blurry Capture (Quality Gate Rejection)", "blurry_rejected.png"),
}

app = FastAPI(title="CAD Part Check & Metrology Inspector", version="1.0.0")
app.mount("/runs", StaticFiles(directory=RUNS_DIR), name="runs")
if os.path.isdir(WEB_DIR):
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


def _safe_filename(name: str | None, fallback: str) -> str:
    base = os.path.basename(name or fallback)
    return base if base else fallback


async def _save_or_fallback(
    upload: UploadFile | None,
    fallback_path: str | None,
    dest_dir: str,
    default_name: str,
    label: str,
) -> str:
    if upload is not None and upload.filename:
        dest = os.path.join(dest_dir, _safe_filename(upload.filename, default_name))
        data = await upload.read()
        if not data:
            raise HTTPException(status_code=400, detail=f"Uploaded file '{label}' is empty.")
        with open(dest, "wb") as f:
            f.write(data)
        return dest
    if fallback_path and os.path.isfile(fallback_path):
        dest = os.path.join(dest_dir, os.path.basename(fallback_path))
        shutil.copy2(fallback_path, dest)
        return dest
    raise HTTPException(status_code=400, detail=f"Missing required input: {label}")


@app.get("/")
def serve_index():
    index_path = os.path.join(WEB_DIR, "index.html")
    if not os.path.isfile(index_path):
        raise HTTPException(status_code=404, detail="Frontend web/index.html not found.")
    return FileResponse(index_path)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/presets")
def list_presets():
    p1_list = []
    for pid, (label, tc, real_name) in P1_PRESETS.items():
        tc_dir = os.path.join(DATA_DIR, tc)
        ready = all(
            os.path.isfile(os.path.join(tc_dir, fn))
            for fn in ("CAD.png", "standin_mask.png", "standin_parts.json", real_name)
        )
        p1_list.append(
            {
                "id": pid,
                "label": label,
                "ready": ready,
                "files": {
                    "cad": f"data/{tc}/CAD.png",
                    "mask": f"data/{tc}/standin_mask.png",
                    "json": f"data/{tc}/standin_parts.json",
                    "real": f"data/{tc}/{real_name}",
                },
            }
        )

    p2_list = []
    p2_dir = os.path.join(DATA_DIR, "p2")
    for pid, (label, img_name) in P2_PRESETS.items():
        ready = all(
            os.path.isfile(os.path.join(p2_dir, fn))
            for fn in ("cad_spec.json", "camera_calib.json", img_name)
        )
        p2_list.append(
            {
                "id": pid,
                "label": label,
                "ready": ready,
                "files": {
                    "cad_spec": "data/p2/cad_spec.json",
                    "calib": "data/p2/camera_calib.json",
                    "image": f"data/p2/{img_name}",
                },
            }
        )
    return {"problem1": p1_list, "problem2": p2_list}


@app.post("/api/problem1/run")
async def run_problem1(
    preset_id: str = Form(default=""),
    cad_file: UploadFile | None = File(default=None),
    mask_file: UploadFile | None = File(default=None),
    json_file: UploadFile | None = File(default=None),
    real_file: UploadFile | None = File(default=None),
):
    run_id = f"p1_{uuid.uuid4().hex[:10]}"
    in_dir = os.path.join(RUNS_DIR, run_id, "inputs")
    out_dir = os.path.join(RUNS_DIR, run_id, "out")
    os.makedirs(in_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    fallbacks = {"cad": None, "mask": None, "json": None, "real": None}
    if preset_id:
        if preset_id not in P1_PRESETS:
            raise HTTPException(status_code=400, detail=f"Unknown Problem 1 preset: {preset_id}")
        _, tc, real_name = P1_PRESETS[preset_id]
        tc_dir = os.path.join(DATA_DIR, tc)
        fallbacks = {
            "cad": os.path.join(tc_dir, "CAD.png"),
            "mask": os.path.join(tc_dir, "standin_mask.png"),
            "json": os.path.join(tc_dir, "standin_parts.json"),
            "real": os.path.join(tc_dir, real_name),
        }

    cad_path = await _save_or_fallback(cad_file, fallbacks["cad"], in_dir, "CAD.png", "CAD image")
    mask_path = await _save_or_fallback(mask_file, fallbacks["mask"], in_dir, "Mask.png", "Stencil mask")
    json_path = await _save_or_fallback(json_file, fallbacks["json"], in_dir, "parts.json", "Parts JSON")
    real_path = await _save_or_fallback(real_file, fallbacks["real"], in_dir, "Real.png", "Real photo")

    try:
        p1.run(cad_path, mask_path, json_path, real_path, out_dir)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Problem 1 execution failed: {exc}") from exc

    with open(os.path.join(out_dir, "report.json"), encoding="utf-8") as f:
        report = json.load(f)

    counts = {"PRESENT": 0, "ABSENT": 0, "REVIEW": 0, "NOT_VISIBLE": 0}
    for part in report["parts"]:
        st = part["status"]
        counts[st] = counts.get(st, 0) + 1
    report["summary_counts"] = counts

    return {
        "run_id": run_id,
        "mode": "problem1",
        "disk_output_dir": out_dir,
        "report": report,
        "images": {
            "summary_side_by_side": f"/runs/{run_id}/out/summary_side_by_side.png",
            "1_present_real": f"/runs/{run_id}/out/1_present_real.png",
            "2_absent_real": f"/runs/{run_id}/out/2_absent_real.png",
            "3_status_cad": f"/runs/{run_id}/out/3_status_cad.png",
        },
        "downloads": {
            "report_json": f"/runs/{run_id}/out/report.json",
            "report_csv": f"/runs/{run_id}/out/report.csv",
        },
    }


@app.post("/api/problem2/run")
async def run_problem2(
    preset_id: str = Form(default=""),
    cad_spec_file: UploadFile | None = File(default=None),
    calib_file: UploadFile | None = File(default=None),
    image_file: UploadFile | None = File(default=None),
):
    run_id = f"p2_{uuid.uuid4().hex[:10]}"
    in_dir = os.path.join(RUNS_DIR, run_id, "inputs")
    out_dir = os.path.join(RUNS_DIR, run_id, "out")
    os.makedirs(in_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    fallbacks = {"cad_spec": None, "calib": None, "image": None}
    if preset_id:
        if preset_id not in P2_PRESETS:
            raise HTTPException(status_code=400, detail=f"Unknown Problem 2 preset: {preset_id}")
        _, img_name = P2_PRESETS[preset_id]
        p2_dir = os.path.join(DATA_DIR, "p2")
        fallbacks = {
            "cad_spec": os.path.join(p2_dir, "cad_spec.json"),
            "calib": os.path.join(p2_dir, "camera_calib.json"),
            "image": os.path.join(p2_dir, img_name),
        }

    cad_spec_path = await _save_or_fallback(
        cad_spec_file, fallbacks["cad_spec"], in_dir, "cad_spec.json", "3D CAD Spec JSON"
    )
    calib_path = await _save_or_fallback(
        calib_file, fallbacks["calib"], in_dir, "camera_calib.json", "Camera Calibration JSON"
    )
    image_path = await _save_or_fallback(
        image_file, fallbacks["image"], in_dir, "capture.png", "Inspection photo"
    )

    try:
        report_obj = run_inspection(cad_spec_path, calib_path, image_path, out_dir)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Problem 2 execution failed: {exc}") from exc

    images = {}
    for key, fname in (
        ("cad_vs_measured", "cad_vs_measured.png"),
        ("metrology_overlay", "metrology_overlay.png"),
        ("1_cad_nominal", "1_cad_nominal.png"),
        ("rejected_quality", "rejected_quality.png"),
    ):
        if os.path.isfile(os.path.join(out_dir, fname)):
            images[key] = f"/runs/{run_id}/out/{fname}"

    return {
        "run_id": run_id,
        "mode": "problem2",
        "disk_output_dir": out_dir,
        "report": asdict(report_obj),
        "images": images,
        "downloads": {
            "report_json": f"/runs/{run_id}/out/report.json",
            "report_csv": f"/runs/{run_id}/out/report.csv",
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("web_app:app", host="127.0.0.1", port=8000, reload=False)

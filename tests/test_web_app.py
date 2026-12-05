"""API and frontend integration tests for code/web_app.py."""
import json
import os
import sys

from fastapi.testclient import TestClient

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CODE_DIR = os.path.join(ROOT, "code")
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from web_app import app  # noqa: E402

client = TestClient(app)


def test_frontend_and_presets():
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "CAD Part Check" in r_home.text

    r_pre = client.get("/api/presets")
    assert r_pre.status_code == 200
    data = r_pre.json()
    assert len(data["problem1"]) == 5
    assert len(data["problem2"]) == 3


def test_problem1_preset_and_custom_partnames_map_upload():
    # 1. Preset run
    r1 = client.post("/api/problem1/run", data={"preset_id": "tc1_Test1"})
    assert r1.status_code == 200
    body = r1.json()
    assert body["report"]["summary_counts"]["ABSENT"] == 2
    assert client.get(body["images"]["summary_side_by_side"]).status_code == 200
    assert client.get(body["downloads"]["report_csv"]).status_code == 200

    # 2. Custom upload with <>_PartNamesToPixelMap.json flat dict format {"part_name": pixel_val}
    tc1 = os.path.join(ROOT, "data", "tc1")
    with open(os.path.join(tc1, "standin_parts.json"), encoding="utf-8") as f:
        orig = next(iter(json.load(f).values()))
    flat_map = {e["Name"]: e["StencilValue"] for e in orig}

    with (
        open(os.path.join(tc1, "CAD.png"), "rb") as f_cad,
        open(os.path.join(tc1, "standin_mask.png"), "rb") as f_mask,
        open(os.path.join(tc1, "Test3.png"), "rb") as f_real,
    ):
        r2 = client.post(
            "/api/problem1/run",
            files={
                "cad_file": ("sample_CAD.png", f_cad, "image/png"),
                "mask_file": ("sample_Mask.png", f_mask, "image/png"),
                "json_file": ("sample_PartNamesToPixelMap.json", json.dumps(flat_map).encode(), "application/json"),
                "real_file": ("sample_Real.jpeg", f_real, "image/png"),
            },
        )
    assert r2.status_code == 200
    parts = {p["name"]: p["status"] for p in r2.json()["report"]["parts"]}
    assert parts["bolt_head (top_left)"] == "ABSENT"
    assert parts["washer (top_left)"] == "PRESENT"


def test_problem2_web_endpoint():
    r = client.post("/api/problem2/run", data={"preset_id": "defects_mixed"})
    assert r.status_code == 200
    body = r.json()
    assert body["report"]["summary_counts"] == {"PASS": 3, "FAIL": 3, "REVIEW": 1, "NOT_VERIFIED": 1}
    assert client.get(body["images"]["cad_vs_measured"]).status_code == 200
    assert client.get(body["downloads"]["report_json"]).status_code == 200


def test_missing_inputs_returns_400():
    r = client.post("/api/problem1/run", data={})
    assert r.status_code == 400

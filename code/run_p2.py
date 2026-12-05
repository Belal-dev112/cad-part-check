"""CLI entrypoint for Problem 2: Location and Dimension Verification.

Usage:
  python code/run_p2.py --cad-spec data/p2/cad_spec.json --calib data/p2/camera_calib.json --image data/p2/nominal_pass.png --out output/p2_nominal_pass
  python code/run_p2.py --demo
"""
import argparse
import os
import sys

_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from problem2.pipeline import run_inspection  # noqa: E402
from problem2.synthetic_station import generate_p2_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="Generate synthetic data/p2 and run all 3 demo scenarios")
    ap.add_argument("--cad-spec", help="Path to 3D CAD assembly JSON")
    ap.add_argument("--calib", help="Path to camera calibration JSON")
    ap.add_argument("--image", help="Path to captured photo")
    ap.add_argument("--out", default="output/p2", help="Output directory")
    ap.add_argument("--show", action="store_true", help="Display output image in an OpenCV window")
    args = ap.parse_args()

    if args.demo:
        cad_path, calib_path, images = generate_p2_dataset("data/p2")
        for name, img_path in images.items():
            run_inspection(cad_path, calib_path, img_path, os.path.join("output", f"p2_{name}"), show=args.show)
        return

    if not (args.cad_spec and args.calib and args.image):
        ap.error("Provide --cad-spec, --calib, and --image, or pass --demo")
    run_inspection(args.cad_spec, args.calib, args.image, args.out, show=args.show)


if __name__ == "__main__":
    main()

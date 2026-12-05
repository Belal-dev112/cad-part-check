#!/bin/sh
# Usage: sh code/run_all.sh   (from the project folder containing code/ and data/)
set -e
python3 code/make_standin_masks.py data
for img in Real Test1 Test2 Test3; do
  python3 code/detect.py --cad data/tc1/CAD.png --mask data/tc1/standin_mask.png \
    --json data/tc1/standin_parts.json --real data/tc1/$img.png --out output/tc1_$img
done
python3 code/detect.py --cad data/tc2/CAD.png --mask data/tc2/standin_mask.png \
  --json data/tc2/standin_parts.json --real data/tc2/Real.png --out output/tc2_Real
python3 code/evaluate.py output

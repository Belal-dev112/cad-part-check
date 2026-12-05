# CAD vs real part presence check

## Run
```
pip install opencv-python numpy
python code/detect.py --cad CAD.png --mask Mask_00_00.bmp --json 0000.json --real Real.png --out output
```
Inputs: CAD render, stencil mask (8, 24 or 32-bit; pixel value = StencilValue), part list JSON, real photo.

Outputs in `--out`:
| File | Content |
|---|---|
| 1_present_real.png | Parts present, highlighted on the real image |
| 2_absent_real.png | Parts absent or needing review, on the real image |
| 3_status_cad.png | Status of every visible part, on the CAD image |
| summary_side_by_side.png | CAD and real side by side |
| report.csv / report.json | Per-part status, reason and scores |

## Method
1. **Alignment:** CAD outline points search for photo edges along their normals; a RANSAC homography is refined over shrinking radii.
2. **Outline score:** fraction of each part's outline found with matching edge orientation, corrected for background clutter, with a small shift and scale search.
3. **Sibling check:** identical parts in one photo are compared. A region much flatter (empty hole) or differently coloured (painted over) than at least two well-matched siblings is marked ABSENT.
4. **Status:** PRESENT, ABSENT, REVIEW (inconclusive) or NOT_VISIBLE (hidden or sliver-thin in this view).

## Results shown in `results/`
The original mask BMPs were not available for these runs, so **stand-in masks** were used
(case 1: hand-traced from the CAD render; case 2: colour segmentation of the CAD render),
with descriptive part names instead of the official JSON names.

| Image | Reported absent |
|---|---|
| Case 1 real | none |
| Case 1 TestImage | top-right washer and bolt head |
| Case 1 TestImage2 | none |
| Case 1 TestImage3 | top-left bolt head (washer still present) |
| Case 2 real | top-left and top-right cover bolts |

All 56 visible-part decisions match labels assigned by eye. **This is not an accuracy figure:**
the method and thresholds were tuned on these same five images, and there is no official ground truth.
Moving each threshold by +/-10% changed at most one decision (MIN_DETAIL x0.9: 55/56).
Reproduce with `sh code/run_all.sh` after placing images as `data/tc1/{CAD,Real,Test1,Test2,Test3}.png`
and `data/tc2/{CAD,Real}.png` (CAD = FG_00.png, Real = BG_00.png, Test1..3 = BG_00_TestImage, 2, 3).

## Limitations
- CAD and photo must be taken from similar viewpoints (alignment starts from identity).
- With real masks, outlines and part names differ, so thresholds should be re-checked.
- Parts hidden in this view are never reported present or absent.
- The check says whether something matching is there, not whether it is the correct size or exactly placed (see Problem 2).
- Parts in the photo but not in the CAD view are not detected (case 1 shows a nut on the inner left wall that the CAD render does not show).

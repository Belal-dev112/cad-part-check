---
title: "Problem Statement 2: Location and Dimension Verification"
---

## Goal

For every part that is present, answer two more questions: is it **where the CAD says**, and is it **the right size**, within tolerance?

## Key design point

One uncalibrated photo and a 2D CAD render can show rough misplacement, but cannot give trustworthy millimetres. Perspective, lens distortion and unknown camera pose all look like position or size error. The system therefore needs the **3D CAD model with tolerances** and a **calibrated capture setup**.

![](architecture.png){width=100%}

## Modules

| Module | What it does | Suggested technology |
|:--|:----------|:---------|
| Capture station | Repeatable images of the assembly | Industrial camera, fixture, diffuse light, ChArUco calibration |
| CAD service | Extracts parts, nominal poses, features, tolerances | OpenCASCADE (STEP), trimesh |
| Image service | Undistorts, rejects blurred or badly exposed shots | OpenCV |
| Pose estimation | Finds the camera pose relative to the assembly | Fiducials or keypoints with PnP, then edge-based refinement |
| Renderer | Produces expected masks, depth and edges per part | Blender or PyRender |
| Presence check | Present, absent or review | Problem 1 pipeline, later a learned verifier |
| Segmentation | Exact outline and type of each real part | Instance segmentation trained on randomized CAD renders, fine-tuned on real photos |
| Measurement | Position, angle and size per part | Sub-pixel edges, circle, ellipse and hexagon fitting, 3D point-cloud registration |
| Decision engine | Compares deviation and uncertainty with tolerance | Rules from the tolerance table |
| Report and review | Overlays, deviation values, traceability | Web API, database, review screen |

## Location check

1. Estimate the pose using **datum features only** (box edges, fixed holes). Parts under test are excluded, so a misplaced part cannot pull the alignment towards itself.
2. Locate the real feature: bolt or washer centre, nut axis, plate corners.
3. Convert to millimetres: intersect the camera ray with the CAD surface (flat faces), or use triangulated or scanned 3D points.
4. Report position error $(\Delta x, \Delta y, \Delta z)$ and rotation error. Ignore spin about a bolt axis unless the drawing controls it.

## Dimension check

| Part | Measured quantity |
|:----|:---------|
| Washer | Outer and inner diameter, thickness (side view or depth) |
| Bolt head or nut | Width across flats, head height |
| Stud or thread end | Protrusion length, diameter |
| Slot or hole | Width, length, centre spacing |
| Plate and box | Length, width, flatness (needs 3D) |

Feature fitting must use real sub-pixel edges. A segmentation mask alone is usually too coarse for measurement.

## Choosing the hardware

| Level | Setup | Suitable for |
|:-|:-------|:---------|
| A | One calibrated camera, fixed fixture | In-plane position and size on flat faces |
| B | Several cameras or stereo | 3D position, hidden faces, heights |
| C | Structured-light or laser scanner | Tight tolerances, flatness, full deviation map |

**Resolution budget:** millimetres per pixel = field-of-view width / image width. For example, 400 mm across 4032 pixels is about 0.1 mm per pixel. Real uncertainty also includes calibration, pose and lighting errors, so it must be measured on reference parts.

## Decision rule

With deviation $d$, tolerance $T$ and measurement uncertainty $U$:

| Condition | Result |
|:----------|:----|
| $\lvert d\rvert + U \le T$ | PASS |
| $\lvert d\rvert - U > T$ | FAIL |
| otherwise | REVIEW |

## Validation and rollout

1. Level A prototype: position offsets on the front face, checked against caliper measurements.
2. Gauge repeatability and reproducibility study; set uncertainty $U$ from its results.
3. Train the segmentation model on synthetic data plus labelled real photos, including missing, shifted and wrong-size parts.
4. Add cameras or a scanner for parts that Level A cannot see or measure accurately enough.

## Main risks

- **Reflective or painted metal:** use diffuse or polarized lighting.
- **Hidden parts:** plan viewpoints from CAD visibility so each part is seen at least once; otherwise report NOT VERIFIED.
- **CAD and product revision mismatch:** store the CAD revision with every inspection.

"""STAND-IN masks, used only because the original Mask_00_00.bmp files could not be downloaded.
Test case 1: hand-traced polygons on the CAD render. Test case 2: colour segmentation of the CAD render.
Part names here are descriptive, not the official JSON names. Delete once the real masks are used.

Usage: python make_standin_masks.py <data_dir>
"""
import json
import sys

import cv2
import numpy as np

# coordinates are on a 2000 x 1500 view of the CAD render
BOX = [(710,111),(730,107),(1280,96),(1296,100),(1524,387),(1512,400),(1472,672),(1413,1004),
       (1398,1021),(730,1052),(710,1038),(665,703),(623,415)]
WASHERS = {"top_left": ((767,519),(70,63)), "top_right": ((1388,498),(68,63)),
           "centre": ((1074,765),(62,55)), "bottom_left": ((810,989),(58,49)),
           "bottom_right": ((1324,965),(57,48))}
HEADS = {"top_left": [(767,477),(812,498),(813,562),(769,583),(721,565),(719,497)],
         "top_right": [(1368,463),(1426,461),(1448,510),(1409,556),(1367,553),(1344,508)],
         "centre": [(1079,730),(1119,752),(1117,798),(1077,819),(1034,801),(1033,751)],
         "bottom_left": [(811,958),(849,976),(848,1020),(810,1037),(771,1021),(772,976)],
         "bottom_right": [(1329,935),(1368,954),(1364,997),(1322,1012),(1287,993),(1292,951)]}
INNER = [(1238,328),(1282,323),(1285,314),(1307,313),(1314,328),(1313,362),(1300,369),
         (1285,367),(1281,358),(1240,357)]
SIDE = [(617,441),(626,443),(633,505),(622,501),(617,480)]


def scaled(pts, k):
    return np.round(np.array(pts) * k).astype(np.int32)


def save(folder, mask, names):
    cv2.imwrite(f"{folder}/standin_mask.png", mask)
    with open(f"{folder}/standin_parts.json", "w") as f:
        json.dump({"standin_mask.png": [{"Name": n, "StencilValue": v} for v, n in names]}, f, indent=2)


def case1(folder):
    h, w = cv2.imread(f"{folder}/CAD.png").shape[:2]
    k = w / 2000
    m, names = np.zeros((h, w), np.uint8), []

    def add(name, painter):
        v = len(names) + 1
        painter(v)
        names.append((v, name))

    add("box", lambda v: cv2.fillPoly(m, [scaled(BOX, k)], v))
    for n, (c, a) in WASHERS.items():
        add(f"washer ({n})", lambda v: cv2.ellipse(m, (int(c[0]*k), int(c[1]*k)),
                                                 (int(a[0]*k), int(a[1]*k)), 0, 0, 360, v, -1))
    for n, p in HEADS.items():
        add(f"bolt_head ({n})", lambda v: cv2.fillPoly(m, [scaled(p, k)], v))
    add("inner_nut_and_stud", lambda v: cv2.fillPoly(m, [scaled(INNER, k)], v))
    add("left_side_bolt_sliver", lambda v: cv2.fillPoly(m, [scaled(SIDE, k)], v))
    save(folder, m, names)


def case2(folder):
    img = cv2.imread(f"{folder}/CAD.png")
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hue, sat, val = [hsv[..., i].astype(int) for i in range(3)]
    kernel = np.ones((7, 7), np.uint8)

    def blobs(sel, min_area):
        sel = cv2.morphologyEx(sel.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        n, lab, st, cen = cv2.connectedComponentsWithStats(sel)
        return [(lab == i, cen[i], st[i]) for i in range(1, n) if st[i, 4] > min_area]

    yellow = blobs((hue >= 15) & (hue <= 35) & (sat > 120) & (val > 25), 800)
    pink = max(blobs((hue >= 160) & (sat > 90) & (val > 30), 5000), key=lambda b: b[2][4])
    teal = max(blobs((hue >= 85) & (hue <= 110) & (val > 30), 5000), key=lambda b: b[2][4])
    h, w = hue.shape
    m, names = np.zeros((h, w), np.uint8), []

    def fill(sel, v, hull=False):
        cnts, _ = cv2.findContours(sel.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        cv2.drawContours(m, [cv2.convexHull(c) if hull else c], -1, v, -1)

    fill(teal[0], 1)
    names.append((1, "box"))
    fill(pink[0], 2, hull=True)
    names.append((2, "side_cover_plate"))
    for sel, (cx, cy), _ in sorted(yellow, key=lambda b: (b[1][1], b[1][0])):
        v = len(names) + 1
        row = "top" if cy < h * 0.45 else "bottom"
        col = "side_edge" if cx < w * 0.3 else ("left" if cx < w * 0.5 else "right")
        fill(sel, v, hull=True)
        names.append((v, f"bolt ({row}_{col})"))
    save(folder, m, names)


if __name__ == "__main__":
    case1(f"{sys.argv[1]}/tc1")
    case2(f"{sys.argv[1]}/tc2")

"""Self-check logika robot_vision tanpa kamera. Jalankan:  D:\\AMR\\venv_vision\\Scripts\\python selfcheck.py"""
import math
import pathlib
import sys

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robot_vision.camera import KINECT_V1_DIST, KINECT_V1_K, bearing, project_to_3d  # noqa: E402
from robot_vision.depth import bbox_depth_m  # noqa: E402
from robot_vision.markers import detect_tags  # noqa: E402

# 1. bearing: tengah = 0, objek di kanan gambar = negatif
assert bearing(319.5) == 0.0
assert bearing(600) < 0 < bearing(50)
assert abs(project_to_3d(319.5 + 525, 239.5, 2.0)[0] - 2.0) < 1e-9

# 2. depth: median di tengah bbox, piksel 0 diabaikan, bbox di luar depth valid -> None
d = np.zeros((480, 640), np.uint16)
d[100:300, 200:400] = 1500
d[200, 300] = 0
assert bbox_depth_m(d, (200, 100, 400, 300)) == 1.5
assert bbox_depth_m(d, (0, 400, 100, 479)) is None
assert bbox_depth_m(d, (-50, -50, 10, 10)) is None  # bbox keluar tepi gambar

# 3. AprilTag: tag sintetis id 3, sisi 200 px, ukuran 0,15 m -> z = fx * 0,15 / 200
side_px, size_m = 200, 0.15
tag = cv2.aruco.generateImageMarker(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), 3, side_px)
img = np.full((480, 640), 255, np.uint8)
img[140:340, 220:420] = tag
tags = detect_tags(img, size_m, KINECT_V1_K, KINECT_V1_DIST)
assert [t[0] for t in tags] == [3], tags
z_expected = KINECT_V1_K[0, 0] * size_m / side_px
assert abs(tags[0][1][2] - z_expected) < 0.01, (tags[0][1], z_expected)

# 4. YOLO11n pada gambar contoh ultralytics (bus.jpg): harus ada 'bus' dan 'person'
model_path = ROOT / 'models' / 'yolo11n.pt'
if model_path.exists():
    from ultralytics import YOLO
    from ultralytics.utils import ASSETS

    from robot_vision.detection import detect
    dets = detect(YOLO(str(model_path)), cv2.imread(str(ASSETS / 'bus.jpg')))
    names = {n for n, _, _ in dets}
    assert {'bus', 'person'} <= names, names
    print(f'YOLO ok: {len(dets)} objek {sorted(names)}')
else:
    print('YOLO dilewati: models/yolo11n.pt tidak ada')

print(f'OK. tag z={tags[0][1][2]:.3f} m (harus {z_expected:.3f}), bearing(600)={math.degrees(bearing(600)):.1f} deg')

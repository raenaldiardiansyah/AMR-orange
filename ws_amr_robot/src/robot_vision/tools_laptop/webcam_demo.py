"""Demo laptop: webcam -> YOLO11n bbox + sudut kiri/kanan + AprilTag (id, jarak). Tombol q = keluar.
Jalankan:  D:\\AMR\\venv_vision\\Scripts\\python webcam_demo.py [--tag-size 0.15] [--cam 0]
Catatan: intrinsik = default Kinect v1, bukan webcam -> jarak tag hanya perkiraan sampai kamera dikalibrasi."""
import argparse
import math
import pathlib
import sys
import time

import cv2

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robot_vision.camera import KINECT_V1_DIST, KINECT_V1_K, bearing  # noqa: E402
from robot_vision.detection import detect  # noqa: E402
from robot_vision.markers import detect_tags  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--cam', type=int, default=0)
ap.add_argument('--tag-size', type=float, default=0.15, help='sisi tag tercetak (m)')
args = ap.parse_args()

from ultralytics import YOLO  # noqa: E402
model = YOLO(str(ROOT / 'models' / 'yolo11n.pt'))
cap = cv2.VideoCapture(args.cam)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    ok, frame = cap.read()
    if not ok:
        sys.exit('Webcam tidak terbaca (coba --cam 1)')
    t0 = time.perf_counter()
    for name, score, (x1, y1, x2, y2) in detect(model, frame):
        deg = math.degrees(bearing((x1 + x2) / 2))
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(frame, f'{name} {score:.2f} {deg:+.0f}deg', (int(x1), int(y1) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    for tag_id, tvec, _ in detect_tags(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                                       args.tag_size, KINECT_V1_K, KINECT_V1_DIST):
        cv2.putText(frame, f'TAG {tag_id}: {tvec[2]:.2f} m', (10, 30 + 25 * tag_id % 400),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(frame, f'{1000 * (time.perf_counter() - t0):.0f} ms', (560, 470),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    cv2.imshow('robot_vision demo (q = keluar)', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()

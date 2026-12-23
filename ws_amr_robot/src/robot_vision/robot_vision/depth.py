"""Jarak objek dari depth Kinect (tanpa ROS)."""
import numpy as np


def bbox_depth_m(depth_mm, bbox, shrink=0.5):
    """Median depth (m) di tengah bbox (lebar/tinggi x shrink). depth_mm = depth registered (mm, 0 = kosong).
    None kalau tidak ada piksel valid (mis. objek < 0,8 m dari Kinect)."""
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = (x2 - x1) * shrink / 2, (y2 - y1) * shrink / 2
    # max(0, ..) juga di batas akhir: indeks negatif di numpy dihitung dari belakang.
    roi = depth_mm[max(0, int(cy - hh)):max(0, int(cy + hh) + 1), max(0, int(cx - hw)):max(0, int(cx + hw) + 1)]
    valid = roi[roi > 0]
    return float(np.median(valid)) / 1000.0 if valid.size else None

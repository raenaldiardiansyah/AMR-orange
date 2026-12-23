"""Geometri kamera pinhole (tanpa ROS)."""
import math

import numpy as np

# shortcut: intrinsik umum Kinect v1 RGB 640x480 (bukan hasil kalibrasi); ganti dengan hasil cameracalibrator (K1).
KINECT_V1_K = np.array([[525.0, 0.0, 319.5],
                        [0.0, 525.0, 239.5],
                        [0.0, 0.0, 1.0]])
KINECT_V1_DIST = np.zeros(5)


def bearing(u, K=KINECT_V1_K):
    """Sudut objek dari sumbu kamera (rad). Positif = di kiri gambar (konvensi ROS, CCW)."""
    return -math.atan2(u - K[0, 2], K[0, 0])


def project_to_3d(u, v, z, K=KINECT_V1_K):
    """Piksel (u, v) + jarak z (m) -> titik (x, y, z) di frame optik kamera (x kanan, y bawah, z depan)."""
    return ((u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z)

"""Deteksi AprilTag 36h11 + pose (tanpa ROS). Jalan di OpenCV 4.6 (apt Ubuntu 24.04) dan >= 4.7 (laptop)."""
import cv2
import numpy as np

_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
if hasattr(cv2.aruco, 'ArucoDetector'):  # OpenCV >= 4.7
    _detector = cv2.aruco.ArucoDetector(_DICT, cv2.aruco.DetectorParameters())

    def _detect(gray):
        return _detector.detectMarkers(gray)
else:  # OpenCV 4.6: API lama
    _params = cv2.aruco.DetectorParameters_create()

    def _detect(gray):
        return cv2.aruco.detectMarkers(gray, _DICT, parameters=_params)


def detect_tags(gray, tag_size_m, K, dist):
    """Hasil: list (id, tvec, rvec). tvec (m) di frame optik kamera: x kanan, y bawah, z depan.
    tag_size_m = sisi kotak hitam terluar tag hasil cetak (ukur dengan penggaris)."""
    corners, ids, _ = _detect(gray)
    if ids is None:
        return []
    h = tag_size_m / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)
    tags = []
    for c, tag_id in zip(corners, ids.flatten()):
        ok, rvec, tvec = cv2.solvePnP(obj, c.reshape(4, 2), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            tags.append((int(tag_id), tvec.flatten(), rvec.flatten()))
    return tags

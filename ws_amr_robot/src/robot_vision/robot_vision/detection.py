"""Deteksi objek YOLO11n (tanpa ROS)."""


def detect(model, bgr, conf=0.4, imgsz=640):
    """model = ultralytics.YOLO(...). Hasil: list (nama_kelas, skor, (x1, y1, x2, y2)) dalam piksel."""
    r = model.predict(bgr, conf=conf, imgsz=imgsz, verbose=False)[0]
    return [(r.names[int(c)], float(p), tuple(b))
            for b, c, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]

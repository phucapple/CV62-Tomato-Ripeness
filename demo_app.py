import sys
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
RAW_MODEL_PATH = BASE_DIR / "models" / "cv62_yolo11n_raw_best.pt"
GW_MODEL_PATH = BASE_DIR / "models" / "cv62_yolo11n_gw_best.pt"

LABELS = {0: "xanh", 1: "chuyen_mau", 2: "chin"}
COLORS = {
    0: (0, 200, 0),     # xanh la
    1: (0, 165, 255),   # cam (chuyen mau)
    2: (0, 0, 230),     # do (chin)
}
CONF_THRES = 0.35


def gray_world(img_bgr):
    img = img_bgr.astype(np.float32)
    b, g, r = img[:, :, 0].mean(), img[:, :, 1].mean(), img[:, :, 2].mean()
    avg = (b + g + r) / 3.0
    img[:, :, 0] *= avg / (b + 1e-6)
    img[:, :, 1] *= avg / (g + 1e-6)
    img[:, :, 2] *= avg / (r + 1e-6)
    return np.clip(img, 0, 255).astype(np.uint8)


def draw_detections(frame, model, title):
    vis = frame.copy()
    res = model.predict(vis, conf=CONF_THRES, verbose=False)[0]
    counts = {0: 0, 1: 0, 2: 0}

    for box in res.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        counts[cls_id] += 1

        color = COLORS.get(cls_id, (255, 255, 255))
        text = f"{LABELS.get(cls_id, str(cls_id))} {conf:.2f}"
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(vis, text, (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    header = f"{title} | X:{counts[0]} C:{counts[1]} D:{counts[2]}"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 32), (20, 20, 20), -1)
    cv2.putText(vis, header, (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return vis


def run_image(img_path, m_raw, m_gw):
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"Khong doc duoc anh: {img_path}")
        return

    left = draw_detections(img, m_raw, "RAW (YOLO11n)")
    right = draw_detections(gray_world(img), m_gw, "GRAY WORLD + AUG")

    # Thu nho neu anh qua to so voi man hinh
    h, w = left.shape[:2]
    max_w = 640
    if w > max_w:
        scale = max_w / w
        left = cv2.resize(left, (int(w * scale), int(h * scale)))
        right = cv2.resize(right, (int(w * scale), int(h * scale)))

    combined = np.hstack([left, right])
    cv2.imshow("CV-62: So sanh RAW vs Gray World (Nhan phim bat ky de thoat)", combined)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_webcam(m_raw, m_gw):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Khong mo duoc webcam!")
        return

    use_gw = True
    print("Dang chay webcam... Bam 'G' de bat/tat Gray World, 'Q' de thoat.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if use_gw:
            vis = draw_detections(gray_world(frame), m_gw, "GW+AUG [G: doi mode]")
        else:
            vis = draw_detections(frame, m_raw, "RAW [G: doi mode]")

        cv2.imshow("CV-62 Demo Webcam", vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("g"):
            use_gw = not use_gw

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    m_raw = YOLO(str(RAW_MODEL_PATH))
    m_gw = YOLO(str(GW_MODEL_PATH))

    if len(sys.argv) > 1:
        run_image(sys.argv[1], m_raw, m_gw)
    else:
        run_webcam(m_raw, m_gw)
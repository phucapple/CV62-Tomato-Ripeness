from pathlib import Path
import cv2
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import f1_score

# Tu dong tim thu muc dataset_yolo
LOCAL_CAND = Path(__file__).resolve().parent.parent / "dataset_yolo"
DL_CAND = Path(r"C:\Users\phuca\Contacts\Downloads\Dataset-Greenhouse_Tomato_AgRob\Dataset-Greenhouse_Tomato_AgRob\dataset_yolo")
DATASET_DIR = LOCAL_CAND if LOCAL_CAND.exists() else DL_CAND


def apply_lighting(img_bgr, mode):
    img = img_bgr.astype(np.float32)
    if mode == "dark":
        return np.clip(img * 0.45, 0, 255).astype(np.uint8)
    elif mode == "yellow":
        img[:, :, 0] *= 0.60
        img[:, :, 1] *= 1.00
        img[:, :, 2] *= 1.25
        return np.clip(img, 0, 255).astype(np.uint8)
    elif mode == "bright":
        return np.clip(img * 1.45 + 25, 0, 255).astype(np.uint8)
    return img_bgr


def gray_world(img_bgr):
    img = img_bgr.astype(np.float32)
    b, g, r = img[:, :, 0].mean(), img[:, :, 1].mean(), img[:, :, 2].mean()
    avg = (b + g + r) / 3.0
    img[:, :, 0] *= avg / (b + 1e-6)
    img[:, :, 1] *= avg / (g + 1e-6)
    img[:, :, 2] *= avg / (r + 1e-6)
    return np.clip(img, 0, 255).astype(np.uint8)


def clahe_lab(img_bgr):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l2, a, b)), cv2.COLOR_LAB2BGR)


def preprocess(img_bgr, method):
    if method == "gw":
        return gray_world(img_bgr)
    elif method == "gw_clahe":
        return clahe_lab(gray_world(img_bgr))
    return img_bgr


def extract_hsv_features(crop_bgr):
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
    h_hist /= h_hist.sum() + 1e-6
    s_hist /= s_hist.sum() + 1e-6
    v_hist /= v_hist.sum() + 1e-6
    means = hsv.mean(axis=(0, 1)) / np.array([180.0, 255.0, 255.0])
    stds = hsv.std(axis=(0, 1)) / np.array([180.0, 255.0, 255.0])
    return np.concatenate([h_hist, s_hist, v_hist, means, stds]).astype(np.float32)


def load_split(split_name, light_mode="normal", method="raw"):
    img_dir = DATASET_DIR / "images" / split_name
    lbl_dir = DATASET_DIR / "labels" / split_name
    X, y = [], []
    for lbl_path in sorted(lbl_dir.glob("*.txt")):
        img_path = None
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
            cand = img_dir / f"{lbl_path.stem}{ext}"
            if cand.exists():
                img_path = cand
                break
        if img_path is None:
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        if light_mode != "normal":
            img = apply_lighting(img, light_mode)
        img = preprocess(img, method)

        h, w = img.shape[:2]
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:])
            x1 = max(0, int((xc - bw / 2) * w))
            y1 = max(0, int((yc - bh / 2) * h))
            x2 = min(w, int((xc + bw / 2) * w))
            y2 = min(h, int((yc + bh / 2) * h))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            X.append(extract_hsv_features(img[y1:y2, x1:x2]))
            y.append(cls_id)

    return np.array(X), np.array(y)


if __name__ == "__main__":
    print(f"Dang doc dataset tu: {DATASET_DIR}")
    methods = [("RAW", "raw"), ("GRAY WORLD", "gw"), ("GW + CLAHE", "gw_clahe")]
    modes = ["normal", "dark", "yellow", "bright"]

    models = {}
    for title, m_key in methods:
        X_tr, y_tr = load_split("train", "normal", m_key)
        clf = make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", class_weight="balanced", random_state=42),
        )
        clf.fit(X_tr, y_tr)
        models[m_key] = clf

    print("\n=== KET QUA HSV + SVM THEO ANH SANG (Macro-F1) ===")
    scores = {m_key: {} for _, m_key in methods}
    for mode in modes:
        row = []
        for title, m_key in methods:
            X_te, y_te = load_split("test", mode, m_key)
            f1 = f1_score(y_te, models[m_key].predict(X_te), average="macro")
            scores[m_key][mode] = f1
            row.append(f"{title}: {f1:.4f}")
        print(f"  {mode:7s} | " + "  ||  ".join(row))

    print("\n=== WORST-LIGHT F1 ===")
    for title, m_key in methods:
        wm = min(modes, key=lambda md: scores[m_key][md])
        print(f"  {title:11s}: {scores[m_key][wm]:.4f} ({wm})")
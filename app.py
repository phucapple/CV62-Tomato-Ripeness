"""
CV-62 | Phân loại độ chín của cà chua trong điều kiện ánh sáng thay đổi
Giao diện tùy chỉnh Sáng / Tối / Ấm + Tông màu nhấn
Upgraded Premium Streamlit UI (Dark AgriTech / CV Studio Theme)
"""

import io
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import streamlit as st

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except Exception:
    HAS_YOLO = False

# =============================================================================
# PAGE CONFIG & PREMIUM THEME CSS
# =============================================================================
st.set_page_config(
    page_title="CV-62 | Phân loại độ chín cà chua",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

  :root {
    --bg: #F5F7F4;
    --surface: #FFFFFF;
    --surface-2: #EEF3EE;
    --border: #D9E2DA;
    --border-accent: rgba(5, 150, 105, 0.40);
    --text: #15211B;
    --muted: #52635A;
    --primary: #0F2A1D;
    --emerald: #059669;
    --emerald-soft: #E6F6EF;
    --crimson: #D93829;
    --crimson-soft: #FDECEB;
    --amber: #D97706;
    --amber-soft: #FEF3C7;
  }

  html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background: linear-gradient(180deg, #EEF4EF 0%, var(--bg) 38%, #F8FAF7 100%) !important;
    color: var(--text) !important;
  }

  #MainMenu, footer { visibility: hidden; }
  header[data-testid="stHeader"] {
    background: rgba(255, 255, 255, 0.82) !important;
    backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
  }

  .block-container {
    padding-top: 3.8rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1380px !important;
  }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: #EDF2EE !important;
    border-right: 1px solid var(--border) !important;
  }
  .sidebar-brand {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-left: 4px solid var(--emerald);
    border-radius: 14px;
    padding: 13px 15px;
    margin-bottom: 14px;
    box-shadow: 0 4px 12px rgba(15, 42, 29, 0.05);
  }
  .sidebar-brand h3 {
    margin: 0 0 2px 0;
    font-size: 1.04rem;
    font-weight: 800;
    color: var(--primary);
    letter-spacing: -0.01em;
  }
  .sidebar-brand p {
    margin: 0;
    font-size: 0.8rem;
    color: var(--muted);
  }
  .sidebar-section {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--emerald);
    margin: 14px 0 6px 0;
  }

  /* Bright Crisp Hero Banner */
  .hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, #FFFFFF 0%, #EEF7F1 58%, #FDF1EF 100%);
    border: 1px solid #D3E0D6;
    border-top: 4px solid var(--primary);
    border-radius: 20px;
    padding: 26px 30px;
    margin-bottom: 18px;
    box-shadow: 0 12px 32px rgba(15, 42, 29, 0.07);
  }
  .hero::after {
    content: "";
    position: absolute;
    top: -60px; right: -40px;
    width: 240px; height: 240px;
    background: radial-gradient(circle, rgba(217, 56, 41, 0.14) 0%, transparent 70%);
    pointer-events: none;
  }
  .hero-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 10px;
  }
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--crimson-soft);
    border: 1px solid rgba(217, 56, 41, 0.25);
    color: var(--crimson);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
  }
  .meta-pills { display: flex; flex-wrap: wrap; gap: 8px; }
  .pill {
    background: #FFFFFF;
    border: 1px solid var(--border);
    color: var(--primary);
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    box-shadow: 0 2px 6px rgba(15, 42, 29, 0.04);
  }
  .hero h1 {
    font-size: 2.05rem;
    font-weight: 800;
    line-height: 1.16;
    letter-spacing: -0.025em;
    margin: 0 0 8px 0;
    color: var(--primary);
  }
  .hero p {
    margin: 0;
    font-size: 0.96rem;
    color: #3D5046;
    max-width: 780px;
    line-height: 1.52;
  }

  /* KPI Cards */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px;
    margin: 12px 0 18px 0;
  }
  .kpi-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 14px 16px;
    box-shadow: 0 4px 14px rgba(15, 42, 29, 0.04);
    transition: border-color 0.2s ease, transform 0.2s ease;
  }
  .kpi-card:hover {
    border-color: var(--border-accent);
    transform: translateY(-1px);
  }
  .kpi-label { font-size: 0.76rem; color: var(--muted); font-weight: 600; margin-bottom: 4px; }
  .kpi-value { font-size: 1.55rem; font-weight: 800; color: var(--primary); letter-spacing: -0.02em; line-height: 1.1; }
  .kpi-sub { font-size: 0.73rem; font-weight: 600; margin-top: 4px; }
  .c-green { color: var(--emerald); }
  .c-amber { color: var(--amber); }
  .c-red { color: var(--crimson); }

  /* White Elevated Cards */
  .glass-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 14px;
    box-shadow: 0 4px 14px rgba(15, 42, 29, 0.04);
  }
  .glass-card h4 { margin: 0 0 8px 0; font-size: 0.98rem; font-weight: 700; color: var(--primary); }
  .glass-card p, .glass-card li { font-size: 0.88rem; color: #36473E; line-height: 1.54; }

  .callout-amber {
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-left: 4px solid var(--amber);
    border-radius: 12px;
    padding: 12px 16px;
    margin-top: 10px;
    font-size: 0.87rem;
    color: #92400E;
  }

  /* Result Headers */
  .panel-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 9px 14px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 12px 12px 0 0;
    border-bottom: none;
    font-size: 0.88rem;
    font-weight: 700;
    color: var(--primary);
  }
  .tag-raw {
    background: #E2E8F0;
    color: #334155;
    font-size: 0.72rem;
    padding: 2px 9px;
    border-radius: 999px;
    font-weight: 700;
  }
  .tag-gw {
    background: var(--emerald-soft);
    color: #047857;
    font-size: 0.72rem;
    padding: 2px 9px;
    border-radius: 999px;
    font-weight: 700;
  }

  /* Tabs */
  div[data-baseweb="tab-list"] {
    gap: 8px;
    background: #FFFFFF;
    padding: 6px;
    border-radius: 14px;
    border: 1px solid var(--border);
    margin-bottom: 14px;
    box-shadow: 0 3px 10px rgba(15, 42, 29, 0.04);
  }
  button[data-baseweb="tab"] {
    border-radius: 10px !important;
    padding: 8px 16px !important;
    color: var(--muted) !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    border: none !important;
  }
  button[data-baseweb="tab"][aria-selected="true"] {
    background: var(--primary) !important;
    color: #FFFFFF !important;
  }
  div[data-baseweb="tab-highlight"] { display: none !important; }

  /* Uploader */
  div[data-testid="stFileUploader"] section {
    background: #FFFFFF !important;
    border: 1.5px dashed rgba(5, 150, 105, 0.45) !important;
    border-radius: 16px !important;
    padding: 16px !important;
  }

  /* Class pills */
  .cls-pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 3px 10px; border-radius: 999px;
    font-size: 0.78rem; font-weight: 600;
  }
  .cls-xanh { background: var(--emerald-soft); color: #047857; }
  .cls-chuyen { background: var(--amber-soft); color: #B45309; }
  .cls-chin { background: var(--crimson-soft); color: #B91C1C; }

  @media (max-width: 768px) {
    .hero { padding: 18px 18px; border-radius: 16px; }
    .hero h1 { font-size: 1.45rem; }
    .kpi-value { font-size: 1.3rem; }
    .block-container { padding-left: 0.85rem !important; padding-right: 0.85rem !important; }
  }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =============================================================================
# DYNAMIC THEME CUSTOMIZER (SIDEBAR)
# =============================================================================
THEMES = {
    "Sáng (AgriTech)": {
        "bg": "#F5F7F4", "bg_grad": "linear-gradient(180deg, #EEF4EF 0%, #F5F7F4 38%, #F8FAF7 100%)",
        "sidebar": "#EDF2EE", "surface": "#FFFFFF", "surface_2": "#EEF3EE",
        "border": "#D9E2DA", "text": "#15211B", "muted": "#52635A", "primary": "#0F2A1D",
        "hero_bg": "linear-gradient(135deg, #FFFFFF 0%, #EEF7F1 58%, #FDF1EF 100%)",
        "hero_sub": "#3D5046", "card_text": "#36473E", "tab_active_text": "#FFFFFF",
        "header_bg": "rgba(255, 255, 255, 0.85)", "shadow": "0 8px 24px rgba(15, 42, 29, 0.06)",
    },
    "Tối (Studio)": {
        "bg": "#080E0C", "bg_grad": "radial-gradient(circle at 12% 0%, #10251C 0%, #080E0C 45%)",
        "sidebar": "#0C1511", "surface": "#0F1915", "surface_2": "#14221C",
        "border": "rgba(255, 255, 255, 0.09)", "text": "#F1F5F3", "muted": "#94A39B", "primary": "#FFFFFF",
        "hero_bg": "linear-gradient(135deg, rgba(16,42,31,0.92) 0%, rgba(12,22,18,0.96) 60%, rgba(44,18,16,0.75) 100%)",
        "hero_sub": "#B7C7BE", "card_text": "#C3D0C8", "tab_active_text": "#08120E",
        "header_bg": "rgba(8, 14, 12, 0.72)", "shadow": "0 16px 36px rgba(0, 0, 0, 0.35)",
    },
    "Ấm (Paper)": {
        "bg": "#FAF6F0", "bg_grad": "linear-gradient(180deg, #F6EFE6 0%, #FAF6F0 45%, #FCF9F5 100%)",
        "sidebar": "#F3ECE2", "surface": "#FFFFFF", "surface_2": "#F5EFE6",
        "border": "#E3D9CB", "text": "#2A2118", "muted": "#6B5D4F", "primary": "#2C1E12",
        "hero_bg": "linear-gradient(135deg, #FFFFFF 0%, #FBF3E8 58%, #FDEEE9 100%)",
        "hero_sub": "#5C4D3E", "card_text": "#4D4033", "tab_active_text": "#FFFFFF",
        "header_bg": "rgba(255, 252, 247, 0.88)", "shadow": "0 8px 24px rgba(44, 30, 18, 0.06)",
    },
}
ACCENTS = {
    "Xanh lá": {"main": "#059669", "soft": "rgba(5, 150, 105, 0.14)"},
    "Đỏ cà chua": {"main": "#D93829", "soft": "rgba(217, 56, 41, 0.13)"},
    "Xanh dương": {"main": "#2563EB", "soft": "rgba(37, 99, 235, 0.13)"},
}

# =============================================================================
# CONSTANTS & VERIFIED BENCHMARK DATA
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
RAW_MODEL_PATH = BASE_DIR / "models" / "cv62_yolo11n_raw_best.pt"
GW_MODEL_PATH = BASE_DIR / "models" / "cv62_yolo11n_gw_best.pt"

CLASS_META = {
    0: {"name": "xanh", "label": "Xanh (Chưa chín)", "hex": "#10B981", "rgb": (16, 185, 129)},
    1: {"name": "chuyen_mau", "label": "Chuyển màu", "hex": "#F59E0B", "rgb": (245, 158, 11)},
    2: {"name": "chin", "label": "Chín (Đỏ)", "hex": "#EF4444", "rgb": (239, 68, 68)},
}

LIGHT_MODES = {
    "Bình thường (Gốc)": "normal",
    "Thiếu sáng (0.45×)": "dark",
    "Đèn LED vàng (B×0.60, R×1.25)": "yellow",
    "Chói sáng (×1.45 + 25)": "bright",
}

BENCHMARK_ROWS = [
    {"Mô hình": "HSV + SVM", "Tiền xử lý": "RAW", "Bình thường": 0.8219, "Thiếu sáng": 0.6793, "LED vàng": 0.3965, "Chói sáng": 0.6180, "Worst-light F1": 0.3965, "Ánh sáng tệ nhất": "yellow", "mAP50": "—"},
    {"Mô hình": "HSV + SVM", "Tiền xử lý": "Gray World", "Bình thường": 0.8514, "Thiếu sáng": 0.6255, "LED vàng": 0.7796, "Chói sáng": 0.6377, "Worst-light F1": 0.6255, "Ánh sáng tệ nhất": "dark", "mAP50": "—"},
    {"Mô hình": "HSV + SVM", "Tiền xử lý": "GW + CLAHE", "Bình thường": 0.7962, "Thiếu sáng": 0.7079, "LED vàng": 0.7590, "Chói sáng": 0.7255, "Worst-light F1": 0.7079, "Ánh sáng tệ nhất": "dark", "mAP50": "—"},
    {"Mô hình": "MobileNetV3-S", "Tiền xử lý": "RAW", "Bình thường": 0.8488, "Thiếu sáng": 0.7881, "LED vàng": 0.3493, "Chói sáng": 0.7585, "Worst-light F1": 0.3493, "Ánh sáng tệ nhất": "yellow", "mAP50": "—"},
    {"Mô hình": "MobileNetV3-S", "Tiền xử lý": "GW + AUG", "Bình thường": 0.7671, "Thiếu sáng": 0.7372, "LED vàng": 0.7086, "Chói sáng": 0.7285, "Worst-light F1": 0.7086, "Ánh sáng tệ nhất": "yellow", "mAP50": "—"},
    {"Mô hình": "YOLO11n", "Tiền xử lý": "RAW", "Bình thường": 0.7162, "Thiếu sáng": 0.6975, "LED vàng": 0.5775, "Chói sáng": 0.6438, "Worst-light F1": 0.5775, "Ánh sáng tệ nhất": "yellow", "mAP50": "0.8177"},
    {"Mô hình": "YOLO11n", "Tiền xử lý": "GW + AUG", "Bình thường": 0.7245, "Thiếu sáng": 0.7214, "LED vàng": 0.7244, "Chói sáng": 0.6763, "Worst-light F1": 0.6763, "Ánh sáng tệ nhất": "bright", "mAP50": "0.8339"},
]

# =============================================================================
# IMAGE PROCESSING & MODEL HELPERS
# =============================================================================
@st.cache_resource(show_spinner=False)
def load_yolo_model(path_str: str):
    if not HAS_YOLO:
        return None
    p = Path(path_str)
    if not p.exists():
        return None
    return YOLO(str(p))


def simulate_lighting(bgr: np.ndarray, mode: str) -> np.ndarray:
    img = bgr.astype(np.float32)
    if mode == "dark":
        img = img * 0.45
    elif mode == "yellow":
        img[:, :, 0] *= 0.60  # Blue
        img[:, :, 2] *= 1.25  # Red
    elif mode == "bright":
        img = img * 1.45 + 25.0
    return np.clip(img, 0, 255).astype(np.uint8)


def apply_gray_world(bgr: np.ndarray) -> np.ndarray:
    result = bgr.astype(np.float32)
    avg_b, avg_g, avg_r = result.mean(axis=(0, 1))
    avg_gray = (avg_b + avg_g + avg_r) / 3.0
    result[:, :, 0] *= avg_gray / (avg_b + 1e-6)
    result[:, :, 1] *= avg_gray / (avg_g + 1e-6)
    result[:, :, 2] *= avg_gray / (avg_r + 1e-6)
    return np.clip(result, 0, 255).astype(np.uint8)


def apply_clahe_lab(bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def run_yolo_and_draw(model, bgr_img: np.ndarray, conf: float):
    t0 = time.perf_counter()
    res = model.predict(bgr_img, conf=conf, verbose=False)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)

    try:
        font_sz = max(13, int(min(pil_img.size) * 0.025))
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_sz)
    except Exception:
        font = ImageFont.load_default()

    detections = []
    counts = {0: 0, 1: 0, 2: 0}
    thickness = max(2, int(min(pil_img.size) * 0.0045))

    if res.boxes is not None and len(res.boxes) > 0:
        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            score = float(box.conf[0].item())
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            meta = CLASS_META.get(cls_id, {"name": f"cls_{cls_id}", "label": f"Lớp {cls_id}", "hex": "#38BDF8", "rgb": (56, 189, 248)})
            color = meta["rgb"]

            counts[cls_id] = counts.get(cls_id, 0) + 1
            detections.append({
                "Lớp": meta["label"],
                "Độ tin cậy": round(score, 3),
                "Tọa độ (x1, y1, x2, y2)": f"{x1}, {y1}, {x2}, {y2}",
            })

            draw.rectangle([x1, y1, x2, y2], outline=color, width=thickness)
            tag = f"{meta['name']} {score:.2f}"
            tb = draw.textbbox((x1, y1), tag, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            ty = max(0, y1 - th - 8)
            draw.rectangle([x1, ty, x1 + tw + 10, ty + th + 6], fill=color)
            draw.text((x1 + 5, ty + 2), tag, fill=(255, 255, 255), font=font)

    return pil_img, detections, counts, elapsed_ms


def render_kpi_strip(total: int, counts: dict, avg_conf: float, ms: float):
    st.markdown(f"""
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Tổng số quả</div>
        <div class="kpi-value">{total}</div>
        <div class="kpi-sub" style="color:#52635A;">phát hiện được</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Xanh (Chưa chín)</div>
        <div class="kpi-value c-green">{counts.get(0, 0)}</div>
        <div class="kpi-sub c-green">lớp 0 · xanh</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Chuyển màu</div>
        <div class="kpi-value c-amber">{counts.get(1, 0)}</div>
        <div class="kpi-sub c-amber">lớp 1 · chuyen_mau</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Chín (Đỏ)</div>
        <div class="kpi-value c-red">{counts.get(2, 0)}</div>
        <div class="kpi-sub c-red">lớp 2 · chin</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Độ tin cậy TB</div>
        <div class="kpi-value">{avg_conf:.1%}</div>
        <div class="kpi-sub" style="color:#52635A;">tốc độ ~{ms:.0f} ms</div>
      </div>
    </div>
    """, unsafe_allow_html=True)


# =============================================================================
# SIDEBAR STUDIO CONTROLS
# =============================================================================
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
      <h3>🍅 CV-62 Studio</h3>
      <p>Phân loại độ chín cà chua</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">Tùy chỉnh giao diện</div>', unsafe_allow_html=True)
    _THEME_KEYS = list(THEMES.keys())
    _QUICK_LABELS = ["☀ Sáng", "🌙 Tối", "☕ Ấm"]
    _LABEL_TO_THEME = dict(zip(_QUICK_LABELS, _THEME_KEYS))
    _THEME_TO_LABEL = dict(zip(_THEME_KEYS, _QUICK_LABELS))

    if "ui_theme" not in st.session_state:
        st.session_state["ui_theme"] = _THEME_KEYS[0]
    if "sb_theme" not in st.session_state:
        st.session_state["sb_theme"] = st.session_state["ui_theme"]
    if "quick_theme_radio" not in st.session_state:
        st.session_state["quick_theme_radio"] = _THEME_TO_LABEL[st.session_state["ui_theme"]]

    def _on_sb_theme_change():
        val = st.session_state["sb_theme"]
        st.session_state["ui_theme"] = val
        st.session_state["quick_theme_radio"] = _THEME_TO_LABEL[val]

    def _on_quick_theme_change():
        val = _LABEL_TO_THEME[st.session_state["quick_theme_radio"]]
        st.session_state["ui_theme"] = val
        st.session_state["sb_theme"] = val

    st.selectbox(
        "Chế độ nền",
        _THEME_KEYS,
        key="sb_theme",
        on_change=_on_sb_theme_change,
    )
    ui_theme_name = st.session_state["ui_theme"]
    ui_accent_name = st.radio("Tông màu nhấn", list(ACCENTS.keys()), horizontal=True, key="ui_accent")

    _t = THEMES[ui_theme_name]
    _a = ACCENTS[ui_accent_name]
    _input_bg = _t['surface'] if ui_theme_name != "Tối (Studio)" else "#14221C"
    _code_bg = "#E6EDE8" if ui_theme_name == "Sáng (AgriTech)" else ("#EFE7DA" if ui_theme_name == "Ấm (Paper)" else "#182821")
    _btn_bg = _t['surface']
    _btn_text = _t['primary']
    _btn_border = _t['border']
    st.markdown(f"""
    <style>
      :root {{
        --bg: {_t['bg']}; --surface: {_t['surface']}; --surface-2: {_t['surface_2']};
        --border: {_t['border']}; --text: {_t['text']}; --muted: {_t['muted']};
        --primary: {_t['primary']}; --emerald: {_a['main']}; --emerald-soft: {_a['soft']};
      }}

      /* 1. FIX FULL-CANVAS BACKGROUND (fixes white outer background in Dark mode) */
      html, body, .stApp,
      [data-testid="stAppViewContainer"],
      [data-testid="stMain"],
      [data-testid="stMainBlockContainer"],
      [data-testid="stAppViewBlockContainer"],
      .main {{
        background-color: {_t['bg']} !important;
        background-image: none !important;
        color: {_t['text']} !important;
        transition: background-color 0.35s ease, color 0.25s ease !important;
      }}
      header[data-testid="stHeader"],
      [data-testid="stToolbar"],
      section[data-testid="stSidebar"],
      section[data-testid="stSidebar"] > div,
      .hero, .kpi-card, .glass-card, .sidebar-brand,
      div[data-testid="stFileUploader"] section,
      div[data-testid="stExpander"],
      div[data-testid="stExpander"] summary,
      div[data-baseweb="select"] > div,
      div[data-baseweb="tab-list"],
      button[data-baseweb="tab"] {{
        transition: background-color 0.32s ease, color 0.25s ease, border-color 0.3s ease, box-shadow 0.3s ease !important;
      }}
      header[data-testid="stHeader"],
      [data-testid="stToolbar"] {{
        background: {_t['header_bg']} !important;
        border-bottom: 1px solid {_t['border']} !important;
      }}
      header[data-testid="stHeader"] *,
      [data-testid="stToolbar"] * {{
        color: {_t['text']} !important;
      }}
      section[data-testid="stSidebar"],
      section[data-testid="stSidebar"] > div {{
        background: {_t['sidebar']} !important;
        border-right: 1px solid {_t['border']} !important;
      }}

      /* Crisp labels & text everywhere */
      .stApp label,
      .stApp label p,
      .stApp [data-testid="stWidgetLabel"],
      .stApp [data-testid="stWidgetLabel"] p,
      .stApp [data-testid="stMarkdownContainer"] p,
      .stApp [data-testid="stMarkdownContainer"] li,
      .stApp [data-testid="stCaptionContainer"],
      .stApp [data-testid="stCaptionContainer"] p,
      section[data-testid="stSidebar"] label,
      section[data-testid="stSidebar"] p,
      section[data-testid="stSidebar"] span,
      section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
        color: {_t['text']} !important;
        opacity: 1 !important;
      }}
      .stApp [data-testid="stCaptionContainer"] p,
      section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
        color: {_t['muted']} !important;
      }}
      .stApp code, section[data-testid="stSidebar"] code {{
        background: {_code_bg} !important;
        color: {_t['primary']} !important;
        border: 1px solid {_t['border']} !important;
        padding: 1px 6px !important;
        border-radius: 6px !important;
      }}

      /* 2. FIX SELECTBOX & DROPDOWN POPOVER (fixes black boxes in Light/Warm mode) */
      div[data-baseweb="select"],
      div[data-baseweb="select"] > div,
      div[data-baseweb="select"] div {{
        background-color: {_input_bg} !important;
        color: {_t['text']} !important;
        border-color: {_t['border']} !important;
      }}
      div[data-baseweb="select"] > div {{
        border: 1px solid {_t['border']} !important;
        border-radius: 10px !important;
      }}
      div[data-baseweb="select"] span,
      div[data-baseweb="select"] input,
      div[data-baseweb="select"] svg {{
        color: {_t['text']} !important;
        fill: {_t['text']} !important;
      }}
      div[data-baseweb="popover"],
      div[data-baseweb="popover"] > div,
      ul[role="listbox"],
      ul[role="listbox"] li,
      li[role="option"] {{
        background-color: {_t['surface']} !important;
        color: {_t['text']} !important;
      }}
      li[role="option"]:hover,
      li[role="option"][aria-selected="true"] {{
        background-color: {_a['soft']} !important;
        color: {_t['primary']} !important;
      }}

      /* 3. FIX FILE UPLOADER */
      div[data-testid="stFileUploader"] section,
      div[data-testid="stFileUploaderDropzone"] {{
        background: {_t['surface']} !important;
        border: 1.5px dashed {_a['main']} !important;
        border-radius: 14px !important;
      }}
      div[data-testid="stFileUploader"] section *,
      div[data-testid="stFileUploaderDropzoneInstructions"] span,
      div[data-testid="stFileUploaderDropzoneInstructions"] small {{
        color: {_t['muted']} !important;
      }}
      div[data-testid="stFileUploader"] button,
      div[data-testid="stFileUploader"] button * {{
        background: {_a['main']} !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
      }}

      /* 4. FIX EXPANDER HEADER (fixes black camera bar in Light/Warm mode) */
      div[data-testid="stExpander"],
      div[data-testid="stExpander"] details,
      div[data-testid="stExpander"] summary,
      div[data-testid="stExpander"] > details > summary {{
        background: {_t['surface']} !important;
        color: {_t['text']} !important;
        border-color: {_t['border']} !important;
        border-radius: 12px !important;
      }}
      div[data-testid="stExpander"] {{
        border: 1px solid {_t['border']} !important;
      }}
      div[data-testid="stExpander"] summary *,
      div[data-testid="stExpander"] summary svg {{
        color: {_t['text']} !important;
        fill: {_t['text']} !important;
      }}
      div[data-testid="stExpanderDetails"] {{
        background: {_t['surface']} !important;
      }}

      div[data-testid="stDownloadButton"] button,
      div[data-testid="stButton"] button {{
        background: {_btn_bg} !important;
        color: {_btn_text} !important;
        border: 1px solid {_btn_border} !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
      }}

      /* Radio pills & Slider */
      div[role="radiogroup"] label div[data-testid="stMarkdownContainer"] p {{
        color: {_t['text']} !important;
        font-weight: 500 !important;
      }}
      div[data-testid="stSlider"] [data-testid="stThumbValue"] {{
        color: {_a['main']} !important;
        font-weight: 700 !important;
      }}

      /* Hero & Custom Cards */
      .hero {{
        background: {_t['hero_bg']} !important;
        border: 1px solid {_t['border']} !important;
        border-top: 4px solid {_a['main']} !important;
        box-shadow: {_t['shadow']} !important;
      }}
      .hero h1 {{ color: {_t['primary']} !important; }}
      .hero p {{ color: {_t['hero_sub']} !important; }}
      .sidebar-brand, .kpi-card, .glass-card, div[data-baseweb="tab-list"] {{
        background: {_t['surface']} !important;
        border: 1px solid {_t['border']} !important;
      }}
      .sidebar-brand {{ border-left: 4px solid {_a['main']} !important; }}
      .sidebar-brand h3, .glass-card h4, .kpi-value {{ color: {_t['primary']} !important; }}
      .glass-card p, .glass-card li {{ color: {_t['card_text']} !important; }}

      /* Tabs */
      button[data-baseweb="tab"] {{
        color: {_t['muted']} !important;
        background: transparent !important;
      }}
      button[data-baseweb="tab"] p {{
        color: {_t['muted']} !important;
      }}
      button[data-baseweb="tab"][aria-selected="true"] {{
        background: {_a['main']} !important;
        color: {_t['tab_active_text']} !important;
        border-radius: 10px !important;
      }}
      button[data-baseweb="tab"][aria-selected="true"] p {{
        color: {_t['tab_active_text']} !important;
      }}
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">Giả lập nguồn sáng</div>', unsafe_allow_html=True)
    selected_light_label = st.selectbox(
        "Điều kiện ánh sáng",
        list(LIGHT_MODES.keys()),
        index=0,
        label_visibility="collapsed",
    )
    light_mode = LIGHT_MODES[selected_light_label]

    st.markdown('<div class="sidebar-section">Tiền xử lý màu</div>', unsafe_allow_html=True)
    use_gw = st.toggle("Áp dụng Gray World", value=True, help="Cân bằng trắng tự động cho mô hình GW + AUG")
    use_clahe = st.toggle("Tăng tương phản CLAHE", value=False, help="Cân bằng sáng cục bộ kênh L (LAB)")

    st.markdown('<div class="sidebar-section">Tham số phát hiện</div>', unsafe_allow_html=True)
    conf_thres = st.slider("Ngưỡng độ tin cậy (Conf)", 0.15, 0.90, 0.35, 0.05)
    compare_mode = st.toggle("So sánh song song RAW vs GW+AUG", value=True)

    st.markdown('<div class="sidebar-section">Trạng thái mô hình</div>', unsafe_allow_html=True)
    raw_model = load_yolo_model(str(RAW_MODEL_PATH))
    gw_model = load_yolo_model(str(GW_MODEL_PATH))

    st.caption(f"{'🟢' if gw_model else '🔴'} YOLO11n GW + AUG (`cv62_yolo11n_gw_best.pt`)")
    st.caption(f"{'🟢' if raw_model else '🔴'} YOLO11n RAW (`cv62_yolo11n_raw_best.pt`)")

    st.divider()
    st.markdown(
        "<div style='font-size:0.78rem; color:#52635A; line-height:1.5;'>"
        "<strong>Lớp nhận diện:</strong><br>"
        "<span class='cls-pill cls-xanh'>● xanh</span> "
        "<span class='cls-pill cls-chuyen'>● chuyển màu</span> "
        "<span class='cls-pill cls-chin'>● chín</span>"
        "</div>",
        unsafe_allow_html=True,
    )

# =============================================================================
# HERO HEADER + QUICK THEME BAR (MOBILE FRIENDLY)
# =============================================================================
_q1, _q2 = st.columns([2.6, 1.6])
with _q2:
    st.radio(
        "Giao diện",
        _QUICK_LABELS,
        horizontal=True,
        label_visibility="collapsed",
        key="quick_theme_radio",
        on_change=_on_quick_theme_change,
    )

st.markdown("""
<div class="hero">
  <div class="hero-top">
    <span class="badge">● CV-62 · Nông nghiệp &amp; IoT</span>

  </div>
  <h1>Phân loại độ chín cà chua dưới ánh sáng thay đổi</h1>
  <p>Hệ thống phát hiện và phân loại 3 mức độ chín (<em>xanh · chuyển màu · chín</em>) tích hợp giả lập 4 môi trường sáng, chuẩn hóa màu Gray World / CLAHE và so sánh trực tiếp giữa YOLO11n RAW và YOLO11n GW + AUG.</p>
</div>
""", unsafe_allow_html=True)

# =============================================================================
# NAVIGATION TABS
# =============================================================================
tab_analyze, tab_bench, tab_about = st.tabs([
    "🔬 Phân tích ảnh trực quan",
    "📊 Kết quả thực nghiệm & Benchmark",
    "📘 Đề tài & Tài nguyên",
])

# -----------------------------------------------------------------------------
# TAB 1: ANALYZE IMAGE
# -----------------------------------------------------------------------------
with tab_analyze:
    uploaded = st.file_uploader(
        "Kéo thả hoặc chọn ảnh cà chua (JPG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="visible",
    )

    with st.expander("📷 Hoặc chụp ảnh trực tiếp bằng camera (điện thoại / webcam)"):
        cam_file = st.camera_input("Chụp ảnh quả cà chua")

    img_source = uploaded or cam_file

    if img_source is None:
        st.markdown("""
        <div class="glass-card" style="text-align:center; padding:34px 20px;">
          <h4>Sẵn sàng phân tích ảnh cà chua</h4>
          <p>Tải lên một bức ảnh ở khung phía trên (hoặc mở camera) và thử chuyển đổi điều kiện sáng ở thanh bên trái<br>để xem hiệu quả của chuẩn hóa màu <strong>Gray World + AUG</strong> dưới đèn LED vàng, thiếu sáng hoặc chói sáng.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        raw_pil = Image.open(img_source).convert("RGB")
        orig_bgr = cv2.cvtColor(np.array(raw_pil), cv2.COLOR_RGB2BGR)
        lit_bgr = simulate_lighting(orig_bgr, light_mode)

        gw_bgr = lit_bgr.copy()
        if use_gw:
            gw_bgr = apply_gray_world(gw_bgr)
        if use_clahe:
            gw_bgr = apply_clahe_lab(gw_bgr)

        if gw_model is None and raw_model is None:
            st.error("Chưa tìm thấy file trọng số mô hình trong thư mục `models/` hoặc chưa cài `ultralytics`. Vui lòng kiểm tra repo.")
        else:
            if compare_mode and raw_model is not None and gw_model is not None:
                c1, c2 = st.columns(2, gap="medium")
                with c1:
                    st.markdown(
                        f'<div class="panel-header"><span>YOLO11n · Ảnh gốc ({selected_light_label})</span><span class="tag-raw">RAW</span></div>',
                        unsafe_allow_html=True,
                    )
                    out_raw, det_raw, cnt_raw, ms_raw = run_yolo_and_draw(raw_model, lit_bgr, conf_thres)
                    st.image(out_raw, use_container_width=True)
                    avg_raw = float(np.mean([d["Độ tin cậy"] for d in det_raw])) if det_raw else 0.0
                    st.caption(f"Phát hiện: **{len(det_raw)} quả** · Tin cậy TB: **{avg_raw:.1%}** · Xử lý: **{ms_raw:.0f} ms**")

                with c2:
                    prep_tag = " + ".join([t for t, on in [("GW", use_gw), ("CLAHE", use_clahe)] if on]) or "Không chuẩn hóa"
                    st.markdown(
                        f'<div class="panel-header"><span>YOLO11n · GW + AUG ({prep_tag})</span><span class="tag-gw">KHUYẾN NGHỊ</span></div>',
                        unsafe_allow_html=True,
                    )
                    out_gw, det_gw, cnt_gw, ms_gw = run_yolo_and_draw(gw_model, gw_bgr, conf_thres)
                    st.image(out_gw, use_container_width=True)
                    avg_gw = float(np.mean([d["Độ tin cậy"] for d in det_gw])) if det_gw else 0.0
                    st.caption(f"Phát hiện: **{len(det_gw)} quả** · Tin cậy TB: **{avg_gw:.1%}** · Xử lý: **{ms_gw:.0f} ms**")

                st.markdown("#### Tổng quan kết quả (YOLO11n GW + AUG)")
                render_kpi_strip(len(det_gw), cnt_gw, avg_gw, ms_gw)
                active_dets, active_img = det_gw, out_gw
            else:
                model_use = gw_model or raw_model
                input_use = gw_bgr if gw_model else lit_bgr
                out_img, active_dets, cnt_use, ms_use = run_yolo_and_draw(model_use, input_use, conf_thres)
                avg_use = float(np.mean([d["Độ tin cậy"] for d in active_dets])) if active_dets else 0.0
                render_kpi_strip(len(active_dets), cnt_use, avg_use, ms_use)
                st.image(out_img, use_container_width=True)
                active_img = out_img

            # Download button & Detection table
            col_tbl, col_dl = st.columns([3, 1], gap="medium")
            with col_tbl:
                if active_dets:
                    st.dataframe(pd.DataFrame(active_dets), use_container_width=True, hide_index=True)
                else:
                    st.info("Không phát hiện quả cà chua nào ở ngưỡng độ tin cậy hiện tại. Hãy thử hạ thanh trượt Conf bên trái.")
            with col_dl:
                buf = io.BytesIO()
                active_img.save(buf, format="PNG")
                st.download_button(
                    "⬇ Tải ảnh kết quả (PNG)",
                    data=buf.getvalue(),
                    file_name="cv62_result.png",
                    mime="image/png",
                    use_container_width=True,
                )

            if use_gw:
                st.markdown(
                    '<div class="callout-amber"><strong>Lưu ý Gray World:</strong> Với ảnh cận cảnh mà 1 quả cà chua đỏ chiếm phần lớn khung hình, nền trắng có thể hơi ngả xanh ngọc (cyan). Tắt <em>Gray World</em> ở thanh bên để so sánh nhanh.</div>',
                    unsafe_allow_html=True,
                )

# -----------------------------------------------------------------------------
# TAB 2: BENCHMARK & EXPERIMENT RESULTS
# -----------------------------------------------------------------------------
with tab_bench:
    st.markdown("""
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">YOLO11n mAP50 (GW + AUG)</div>
        <div class="kpi-value c-green">0.8339</div>
        <div class="kpi-sub c-green">+1.68% so với RAW (0.8171)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">MobileNetV3-S dưới LED vàng</div>
        <div class="kpi-value c-red">+35.9%</div>
        <div class="kpi-sub c-red">0.3493 → 0.7086 Macro-F1</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">HSV + SVM Worst-light F1</div>
        <div class="kpi-value c-amber">0.7079</div>
        <div class="kpi-sub c-amber">GW + CLAHE (+31.1% vs RAW)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">YOLO11n Worst-light F1</div>
        <div class="kpi-value">0.6763</div>
        <div class="kpi-sub c-green">+9.88% vs RAW (0.5775)</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    df_bench = pd.DataFrame(BENCHMARK_ROWS)

    st.markdown("#### Biểu đồ Macro-F1 qua 4 điều kiện ánh sáng")
    model_filter = st.radio(
        "Chọn mô hình hiển thị",
        ["YOLO11n", "MobileNetV3-S", "HSV + SVM"],
        horizontal=True,
        label_visibility="collapsed",
    )
    sub = df_bench[df_bench["Mô hình"] == model_filter].set_index("Tiền xử lý")[
        ["Bình thường", "Thiếu sáng", "LED vàng", "Chói sáng"]
    ].T
    st.bar_chart(sub, height=340, use_container_width=True)

    st.markdown("#### Bảng tổng hợp trên tập Test (64 ảnh · 912 instance)")
    st.dataframe(
        df_bench.style.format({
            "Bình thường": "{:.4f}",
            "Thiếu sáng": "{:.4f}",
            "LED vàng": "{:.4f}",
            "Chói sáng": "{:.4f}",
            "Worst-light F1": "{:.4f}",
        }),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Ghi chú: Stress test 4 nguồn sáng của YOLO11n sử dụng ảnh nén lại JPEG. Kiểm thử gốc không giả lập đạt "
        "mAP50 = 0.8171 (RAW) / 0.8339 (GW+AUG), mAP50-95 = 0.5649 / 0.5740, suy luận ~4.2 ms/ảnh (T4 GPU)."
    )

    c_a, c_b = st.columns(2, gap="medium")
    with c_a:
        st.markdown("""
        <div class="glass-card">
          <h4>Đánh đổi Normal vs Worst-light</h4>
          <p>Trên ảnh ánh sáng thường, RAW đạt điểm cao hơn với <em>MobileNetV3-S</em> (0.8488 vs 0.7671) nhưng sụt mạnh xuống 0.3493 khi gặp đèn LED vàng. Chuẩn hóa màu đánh đổi nhẹ ở ảnh chuẩn để giữ hiệu năng ổn định trong thực tế.</p>
        </div>
        """, unsafe_allow_html=True)
    with c_b:
        st.markdown("""
        <div class="glass-card">
          <h4>Vì sao chọn YOLO11n (GW + AUG) cho Web Demo?</h4>
          <p>Vừa phát hiện bounding box vừa phân loại 3 mức độ chín trong 1 lần suy luận (~4.2 ms/ảnh trên GPU), đạt <strong>mAP50 = 0.8339</strong> và nâng <strong>Worst-light F1</strong> từ 0.5775 lên 0.6763.</p>
        </div>
        """, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# TAB 3: ABOUT & RESOURCES
# -----------------------------------------------------------------------------
with tab_about:
    c_left, c_right = st.columns(2, gap="medium")
    with c_left:
        st.markdown("""
        <div class="glass-card">
          <h4>Bộ dữ liệu AgRobTomato (3 lớp chuẩn hóa)</h4>
          <p>Dữ liệu Pascal VOC gốc gồm <strong>449 ảnh</strong> (14 XML rỗng). Sau khi lọc còn <strong>435 ảnh hợp lệ</strong> với <strong>6.084 bounding box</strong>, chia phân tầng <strong>70 / 15 / 15</strong> (<code>SEED=42</code>).</p>
          <ul>
            <li><strong>0: xanh</strong> ← <code>unriped</code> (5.594 bbox · test 838)</li>
            <li><strong>1: chuyen_mau</strong> ← <code>breaking</code> (276 bbox · test 46)</li>
            <li><strong>2: chin</strong> ← <code>reddish + riped</code> (214 bbox · test 28)</li>
          </ul>
        </div>
        """, unsafe_allow_html=True)
    with c_right:
        st.markdown("""
        <div class="glass-card">
          <h4>Hướng phát triển tiếp theo</h4>
          <ul>
            <li>Tự thu ảnh cùng quả cà chua dưới nhiều nguồn sáng khác nhau, ghi <strong>ID quả</strong> và chia train/test theo quả.</li>
            <li>Tích hợp <strong>ESP32 + cảm biến BH1750</strong> đo cường độ sáng (lux) làm đặc trưng phụ trợ.</li>
            <li>Cải tiến cân bằng trắng cục bộ nhằm giảm hiện tượng lệch nền xanh ngọc (cyan shift) của Gray World.</li>
          </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="glass-card">
      <h4>Tài nguyên &amp; Liên kết dự án</h4>
      <ul>
        <li><strong>Dataset (Zenodo, CC BY 4.0):</strong> <a href="https://doi.org/10.5281/zenodo.5596799" target="_blank" style="color:#059669;">https://doi.org/10.5281/zenodo.5596799</a></li>
        <li><strong>Related Work 1 (MDPI Agronomy, 2022):</strong> <a href="https://www.mdpi.com/2073-4395/12/2/356" target="_blank" style="color:#059669;">https://www.mdpi.com/2073-4395/12/2/356</a></li>
        <li><strong>Related Work 2 (CET Journal, 2024):</strong> <a href="https://www.cetjournal.it/index.php/cet/article/view/CET24114139" target="_blank" style="color:#059669;">https://www.cetjournal.it/index.php/cet/article/view/CET24114139</a></li>
        <li><strong>Mã nguồn GitHub:</strong> <a href="https://github.com/phucapple/CV62-Tomato-Ripeness" target="_blank" style="color:#059669;">https://github.com/phucapple/CV62-Tomato-Ripeness</a></li>
      </ul>
    </div>
    """, unsafe_allow_html=True)

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

st.set_page_config(
    page_title="CV-62 | Phân loại độ chín cà chua",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================= CSS GIAO DIEN =================
st.markdown("""
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    .hero-box {
        background: linear-gradient(135deg, #161b22 0%, #1f2937 60%, #2a1818 100%);
        border: 1px solid #30363d;
        border-radius: 16px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(239, 68, 68, 0.16);
        color: #fca5a5;
        border: 1px solid rgba(239, 68, 68, 0.35);
        border-radius: 999px;
        padding: 0.2rem 0.75rem;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #f9fafb;
        margin: 0;
        line-height: 1.25;
    }
    .hero-sub {
        color: #9ca3af;
        margin-top: 0.35rem;
        margin-bottom: 0;
        font-size: 0.95rem;
    }
    .kpi-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 14px;
        padding: 1rem 1.1rem;
        margin-bottom: 0.8rem;
    }
    .kpi-label {
        color: #9ca3af;
        font-size: 0.82rem;
        font-weight: 500;
    }
    .kpi-value {
        color: #f9fafb;
        font-size: 1.85rem;
        font-weight: 700;
        margin-top: 0.15rem;
    }
    .kpi-sub {
        color: #6b7280;
        font-size: 0.78rem;
    }
    .verdict-box {
        background: #112119;
        border: 1px solid #1f6f4a;
        border-left: 5px solid #22c55e;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin: 0.8rem 0 1.1rem 0;
        color: #ecfdf5;
    }
    .verdict-title {
        font-weight: 700;
        font-size: 1.05rem;
        margin-bottom: 0.35rem;
        color: #4ade80;
    }
    .panel-header {
        font-size: 1.02rem;
        font-weight: 600;
        color: #f3f4f6;
        margin-bottom: 0.45rem;
    }
</style>
""", unsafe_allow_html=True)

# ================= CAU HINH =================
BASE_DIR = Path(__file__).resolve().parent
RAW_MODEL_PATH = BASE_DIR / "models" / "cv62_yolo11n_raw_best.pt"
GW_MODEL_PATH = BASE_DIR / "models" / "cv62_yolo11n_gw_best.pt"

LABELS = {0: "xanh", 1: "chuyen_mau", 2: "chin"}
COLORS_BGR = {
    0: (80, 200, 40),     # xanh la
    1: (0, 165, 255),     # cam
    2: (60, 60, 235),     # do
}
LIGHT_MODES = {
    "Bình thường": "normal",
    "Thiếu sáng (0.45×)": "dark",
    "Đèn LED vàng": "yellow",
    "Chói sáng": "bright",
}


@st.cache_resource
def load_models():
    return YOLO(str(RAW_MODEL_PATH)), YOLO(str(GW_MODEL_PATH))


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


def detect_and_draw(img_bgr, model, conf_thres):
    vis = img_bgr.copy()
    res = model.predict(vis, conf=conf_thres, verbose=False)[0]
    counts = {0: 0, 1: 0, 2: 0}
    confs = []

    for box in res.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        counts[cls_id] += 1
        confs.append(conf)

        color = COLORS_BGR.get(cls_id, (255, 255, 255))
        label = f"{LABELS.get(cls_id, str(cls_id))} {conf:.2f}"
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(vis, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(
            vis, label, (x1 + 3, max(th + 2, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
        )

    avg_conf = float(np.mean(confs)) if confs else 0.0
    return vis, cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), counts, avg_conf


def choose_best(raw_cnt, raw_conf, gw_cnt, gw_conf):
    raw_total = sum(raw_cnt.values())
    gw_total = sum(gw_cnt.values())
    raw_score = raw_total * (0.4 + raw_conf)
    gw_score = gw_total * (0.4 + gw_conf)

    if raw_total == 0 and gw_total == 0:
        return "none", "Chưa phát hiện quả cà chua nào. Hãy thử giảm ngưỡng Confidence hoặc dùng ảnh chụp rõ nhiều quả."
    if gw_score >= raw_score:
        return "gw", (
            f"Điểm tổng hợp cao hơn ({gw_score:.2f} vs {raw_score:.2f}) — bắt được {gw_total} quả "
            f"(độ tin cậy TB {gw_conf:.1%}) so với {raw_total} quả ({raw_conf:.1%}) của ảnh gốc."
        )
    return "raw", (
        f"Điểm tổng hợp cao hơn ({raw_score:.2f} vs {gw_score:.2f}) — bắt được {raw_total} quả "
        f"(độ tin cậy TB {raw_conf:.1%}) so với {gw_total} quả ({gw_conf:.1%}) của Gray World."
    )


def render_kpi(title, value, subtitle, accent_color):
    st.markdown(f"""
    <div class="kpi-card" style="border-top: 3px solid {accent_color};">
        <div class="kpi-label">{title}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)


# ================= HEADER =================
st.markdown("""
<div class="hero-box">
    <div class="hero-badge">CV-62 · THỊ GIÁC MÁY TÍNH · NÔNG NGHIỆP &amp; IoT</div>
    <h1 class="hero-title">Phân loại độ chín cà chua dưới ánh sáng thay đổi</h1>
    <p class="hero-sub">So sánh trực tiếp YOLO11n gốc và YOLO11n + chuẩn hóa màu Gray World · tự động chọn kết quả đáng tin cậy hơn.</p>
</div>
""", unsafe_allow_html=True)

# ================= SIDEBAR =================
with st.sidebar:
    st.markdown("### Điều khiển")
    source = st.radio("Nguồn ảnh đầu vào", ["Tải ảnh lên", "Chụp từ Webcam"])
    light_label = st.selectbox("Giả lập điều kiện ánh sáng", list(LIGHT_MODES.keys()))
    conf_thres = st.slider("Ngưỡng độ tin cậy (Confidence)", 0.10, 0.90, 0.35, 0.05)

    st.divider()
    st.markdown("### Điểm nổi bật (tập Test)")
    st.metric("YOLO11n mAP50", "0.8339", "+0.0168 vs RAW")
    st.metric("YOLO Worst-light F1", "0.6763", "+0.0988 vs RAW")
    st.metric("MobileNet Worst-light", "0.7086", "+0.3593 vs RAW")
    st.caption("Đã hoàn thiện 3/3 mô hình: HSV+SVM, MobileNetV3-Small, YOLO11n.")

m_raw, m_gw = load_models()
tab_demo, tab_report = st.tabs(["Phân tích ảnh", "Kết quả thực nghiệm"])

# ================= TAB 1: DEMO =================
with tab_demo:
    img_file = (
        st.file_uploader("Kéo-thả hoặc chọn ảnh cà chua (.jpg, .png)", type=["jpg", "jpeg", "png"])
        if source == "Tải ảnh lên"
        else st.camera_input("Chụp ảnh cà chua bằng Webcam")
    )

    if img_file is not None:
        file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
        img_orig = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        img_input = apply_lighting(img_orig, LIGHT_MODES[light_label])

        raw_bgr, raw_rgb, raw_cnt, raw_conf = detect_and_draw(img_input, m_raw, conf_thres)
        gw_bgr, gw_rgb, gw_cnt, gw_conf = detect_and_draw(gray_world(img_input), m_gw, conf_thres)
        winner, reason = choose_best(raw_cnt, raw_conf, gw_cnt, gw_conf)

        if winner == "none":
            st.warning(reason)
        else:
            win_name = "YOLO11n + Gray World (GW+AUG)" if winner == "gw" else "YOLO11n (Ảnh gốc)"
            win_cnt = gw_cnt if winner == "gw" else raw_cnt
            win_conf = gw_conf if winner == "gw" else raw_conf
            win_bgr = gw_bgr if winner == "gw" else raw_bgr
            win_total = sum(win_cnt.values())

            st.markdown(f"""
            <div class="verdict-box">
                <div class="verdict-title">KẾT LUẬN TỰ ĐỘNG — Chọn {win_name}</div>
                <div>Ánh sáng đang test: <b>{light_label}</b> · Phát hiện: <b>{win_total} quả</b>
                (Xanh: <b>{win_cnt[0]}</b> · Chuyển màu: <b>{win_cnt[1]}</b> · Chín: <b>{win_cnt[2]}</b>)
                · Độ tin cậy TB: <b>{win_conf:.1%}</b></div>
                <div style="color:#a7f3d0; font-size:0.88rem; margin-top:0.25rem;">{reason}</div>
            </div>
            """, unsafe_allow_html=True)

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi("Tổng số quả", win_total, f"Conf TB: {win_conf:.1%}", "#60a5fa")
            with k2:
                render_kpi("Xanh (unriped)", win_cnt[0], "Chưa chín", "#22c55e")
            with k3:
                render_kpi("Chuyển màu (breaking)", win_cnt[1], "Đang chín", "#f59e0b")
            with k4:
                render_kpi("Chín (reddish/riped)", win_cnt[2], "Thu hoạch được", "#ef4444")

            col_l, col_r = st.columns(2)
            with col_l:
                tag_l = " — ĐƯỢC CHỌN" if winner == "raw" else ""
                st.markdown(f'<div class="panel-header">YOLO11n Ảnh gốc{tag_l}</div>', unsafe_allow_html=True)
                st.image(raw_rgb, use_container_width=True)
            with col_r:
                tag_r = " — ĐƯỢC CHỌN" if winner == "gw" else ""
                st.markdown(f'<div class="panel-header">YOLO11n Gray World + Aug{tag_r}</div>', unsafe_allow_html=True)
                st.image(gw_rgb, use_container_width=True)

            ok, png_buf = cv2.imencode(".png", win_bgr)
            if ok:
                st.download_button(
                    label="Tải ảnh kết quả đã gán nhãn (.png)",
                    data=png_buf.tobytes(),
                    file_name=f"cv62_{winner}_{LIGHT_MODES[light_label]}.png",
                    mime="image/png",
                )

            with st.expander("Xem bảng đối chiếu chi tiết 2 mô hình", expanded=True):
                df_cmp = pd.DataFrame([
                    {
                        "Mô hình": "YOLO11n (Ảnh gốc)",
                        "Tổng quả": sum(raw_cnt.values()),
                        "Xanh": raw_cnt[0],
                        "Chuyển màu": raw_cnt[1],
                        "Chín": raw_cnt[2],
                        "Độ tin cậy TB": f"{raw_conf:.1%}",
                        "Trạng thái": "Được chọn" if winner == "raw" else "-",
                    },
                    {
                        "Mô hình": "YOLO11n + Gray World + Aug",
                        "Tổng quả": sum(gw_cnt.values()),
                        "Xanh": gw_cnt[0],
                        "Chuyển màu": gw_cnt[1],
                        "Chín": gw_cnt[2],
                        "Độ tin cậy TB": f"{gw_conf:.1%}",
                        "Trạng thái": "Được chọn" if winner == "gw" else "-",
                    },
                ])
                st.dataframe(df_cmp, use_container_width=True, hide_index=True)
    else:
        st.info("Tải một ảnh cà chua (hoặc chuyển sang Webcam bên thanh trái) để xem hệ thống phân tích và tự kết luận.")

# ================= TAB 2: BAO CAO =================
with tab_report:
    r1, r2, r3, r4 = st.columns(4)
    with r1:
        render_kpi("Ảnh hợp lệ", "435", "Đã lọc 14 ảnh rỗng / 449 gốc", "#60a5fa")
    with r2:
        render_kpi("Tổng đối tượng", "6.084", "5.594 xanh · 276 cm · 214 chín", "#22c55e")
    with r3:
        render_kpi("YOLO11n mAP50", "0.8339", "Tăng +0.0168 so với ảnh gốc", "#f59e0b")
    with r4:
        render_kpi("MobileNet Worst-light", "0.7086", "+35.93% so với RAW (0.3493)", "#ef4444")

    c_chart1, c_chart2 = st.columns(2)
    with c_chart1:
        st.markdown("#### YOLO11n — Macro-F1 theo ánh sáng")
        df_light_yolo = pd.DataFrame({
            "RAW (Ảnh gốc)": [0.7162, 0.6975, 0.5775, 0.6438],
            "Gray World + Aug": [0.7245, 0.7214, 0.7244, 0.6763],
        }, index=["Bình thường", "Thiếu sáng", "Đèn LED vàng", "Chói sáng"])
        st.bar_chart(df_light_yolo)

    with c_chart2:
        st.markdown("#### MobileNetV3-Small — Macro-F1 theo ánh sáng")
        df_light_mbn = pd.DataFrame({
            "RAW (Ảnh gốc)": [0.8488, 0.7881, 0.3493, 0.7585],
            "Gray World + Aug": [0.7671, 0.7372, 0.7086, 0.7285],
        }, index=["Bình thường", "Thiếu sáng", "Đèn LED vàng", "Chói sáng"])
        st.bar_chart(df_light_mbn)

    st.markdown("#### Tổng hợp 3/3 mô hình trên tập Test (AgRobTomato)")
    df_all = pd.DataFrame([
        {
            "Mô hình": "HSV + SVM (Ảnh gốc)",
            "Nhiệm vụ": "Phân loại (crop chuẩn)",
            "mAP50": "-",
            "mAP50-95": "-",
            "Macro-F1": "0.8219",
            "Worst-light F1": "-",
        },
        {
            "Mô hình": "HSV + SVM (Gray World)",
            "Nhiệm vụ": "Phân loại (crop chuẩn)",
            "mAP50": "-",
            "mAP50-95": "-",
            "Macro-F1": "0.8514",
            "Worst-light F1": "-",
        },
        {
            "Mô hình": "MobileNetV3-Small (Ảnh gốc)",
            "Nhiệm vụ": "Phân loại (crop chuẩn)",
            "mAP50": "-",
            "mAP50-95": "-",
            "Macro-F1": "0.8488",
            "Worst-light F1": "0.3493 (yellow)",
        },
        {
            "Mô hình": "MobileNetV3-Small (GW+AUG)",
            "Nhiệm vụ": "Phân loại (crop chuẩn)",
            "mAP50": "-",
            "mAP50-95": "-",
            "Macro-F1": "0.7671",
            "Worst-light F1": "0.7086 (yellow)",
        },
        {
            "Mô hình": "YOLO11n (Ảnh gốc)",
            "Nhiệm vụ": "Phát hiện + Phân loại",
            "mAP50": "0.8171",
            "mAP50-95": "0.5649",
            "Macro-F1": "0.7219",
            "Worst-light F1": "0.5775 (yellow)",
        },
        {
            "Mô hình": "YOLO11n (Gray World + Aug)",
            "Nhiệm vụ": "Phát hiện + Phân loại",
            "mAP50": "0.8339",
            "mAP50-95": "0.5740",
            "Macro-F1": "0.7245",
            "Worst-light F1": "0.6763 (bright)",
        },
    ])
    st.dataframe(df_all, use_container_width=True, hide_index=True)

    st.info(
        "**Nhận xét chính:** Ở ánh sáng bình thường, MobileNetV3 ảnh gốc đạt Macro-F1 cao (`0.8488`), "
        "nhưng khi gặp ánh sáng đèn vàng thì tụt mạnh xuống `0.3493`. Kết hợp **Gray World + Augmentation** "
        "giúp MobileNetV3 giữ được **`0.7086` (+35.93%)** và YOLO11n tăng Worst-light F1 từ `0.5775` lên **`0.6763` (+9.88%)**."
    )
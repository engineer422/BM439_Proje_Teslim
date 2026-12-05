from pathlib import Path
import time
import cv2
import gdown
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO, RTDETR

st.set_page_config(page_title="BM439 | Bitki Hastalığı Tespiti", page_icon="🌿", layout="wide")

WEIGHT_SOURCES = {
    "weights/best_rtdetr.pt": "1FfpKdYAmQch8gWkL9jSSvpxQXroTWvSj",
    "weights/best_yolov8n_clahe.pt": "11H9tStZ-TF_a5Hz33HTbwGFXb8pUxtCp",
}


def ensure_weights() -> None:
    Path("weights").mkdir(parents=True, exist_ok=True)
    for local_path, drive_id in WEIGHT_SOURCES.items():
        target = Path(local_path)
        if not target.exists() or target.stat().st_size < 1_000_000:
            with st.spinner(f"Model ağırlığı indiriliyor: {target.name} ..."):
                gdown.download(id=drive_id, output=str(target), quiet=True)


def apply_hsv_v_clahe(image_bgr: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    v_clahe = clahe.apply(v)
    return cv2.cvtColor(cv2.merge((h, s, v_clahe)), cv2.COLOR_HSV2BGR)


@st.cache_resource
def load_detector(weight_path: str):
    ensure_weights()
    return RTDETR(weight_path) if "rtdetr" in weight_path.lower() else YOLO(weight_path)


def run_inference(weight_path: str, img_bgr: np.ndarray, conf: float):
    detector = load_detector(weight_path)
    t0 = time.perf_counter()
    results = detector.predict(source=img_bgr, imgsz=640, conf=conf, verbose=False)
    infer_ms = (time.perf_counter() - t0) * 1000.0
    plotted_rgb = cv2.cvtColor(results[0].plot(), cv2.COLOR_BGR2RGB)
    rows = []
    if results[0].boxes is not None:
        for b in results[0].boxes:
            cls_id = int(b.cls.item())
            rows.append({
                "ID": cls_id,
                "Sınıf": detector.names.get(cls_id, str(cls_id)),
                "Güven": round(float(b.conf.item()), 4),
            })
    return plotted_rgb, infer_ms, rows


st.title("🌿 Bitki Hastalıkları ve Zararlıların Nesne Tespiti")
st.caption("BM439 – Bilgisayarlı Görme | HSV-CLAHE Ön İşleme + YOLOv8n & RT-DETR-L")

with st.sidebar:
    st.header("⚙️ Kontrol Paneli")
    input_mode = st.radio("Görüntü Kaynağı", ["📁 Dosya Yükle", "📷 Kameradan Çek"])
    run_mode = st.selectbox(
        "Çalışma Modu",
        ["Tek Model (RT-DETR-L)", "Tek Model (YOLOv8n)", "⚔️ İki Modeli Yan Yana Kıyasla"],
    )
    use_clahe = st.checkbox("HSV V-Kanalı CLAHE Uygula", value=True)
    clip_limit = st.slider("CLAHE Clip Limit", 1.0, 4.0, 2.0, 0.5, disabled=not use_clahe)
    conf_thresh = st.slider("Güven Eşiği (Confidence)", 0.10, 0.90, 0.25, 0.05)

image_source = (
    st.file_uploader("Yaprak görüntüsü seçin (JPG / PNG)", type=["jpg", "jpeg", "png"])
    if input_mode == "📁 Dosya Yükle"
    else st.camera_input("Kamerayla yaprak görüntüsü çekin")
)

if image_source is not None:
    raw_rgb = np.array(Image.open(image_source).convert("RGB"))
    raw_bgr = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR)
    proc_bgr = apply_hsv_v_clahe(raw_bgr, clip_limit) if use_clahe else raw_bgr.copy()
    proc_rgb = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB)

    rtdetr_path = "weights/best_rtdetr.pt"
    yolo_path = "weights/best_yolov8n_clahe.pt"

    if run_mode == "⚔️ İki Modeli Yan Yana Kıyasla":
        rt_img, rt_ms, rt_rows = run_inference(rtdetr_path, proc_bgr, conf_thresh)
        yo_img, yo_ms, yo_rows = run_inference(yolo_path, proc_bgr, conf_thresh)

        m1, m2, m3 = st.columns(3)
        m1.metric("RT-DETR-L Süre", f"{rt_ms:.1f} ms", f"{len(rt_rows)} tespit")
        m2.metric("YOLOv8n Süre", f"{yo_ms:.1f} ms", f"{len(yo_rows)} tespit")
        m3.metric("Hız Farkı", f"{rt_ms / max(yo_ms, 0.1):.1f}x", "YOLOv8n daha hızlı")

        c1, c2, c3 = st.columns(3)
        c1.image(proc_rgb, caption="Girdi (CLAHE Aktif)" if use_clahe else "Ham Girdi", use_container_width=True)
        c2.image(rt_img, caption=f"RT-DETR-L ({rt_ms:.1f} ms)", use_container_width=True)
        c3.image(yo_img, caption=f"YOLOv8n ({yo_ms:.1f} ms)", use_container_width=True)

        t1, t2 = st.columns(2)
        with t1:
            st.subheader("RT-DETR-L Tespitleri")
            st.dataframe(pd.DataFrame(rt_rows) if rt_rows else pd.DataFrame(columns=["ID", "Sınıf", "Güven"]), use_container_width=True)
        with t2:
            st.subheader("YOLOv8n Tespitleri")
            st.dataframe(pd.DataFrame(yo_rows) if yo_rows else pd.DataFrame(columns=["ID", "Sınıf", "Güven"]), use_container_width=True)
    else:
        w_file = rtdetr_path if "RT-DETR-L" in run_mode else yolo_path
        out_img, infer_ms, rows = run_inference(w_file, proc_bgr, conf_thresh)
        c1, c2, c3 = st.columns(3)
        c1.image(raw_rgb, caption="1. Ham Görüntü", use_container_width=True)
        c2.image(proc_rgb, caption="2. CLAHE Ön İşleme" if use_clahe else "2. Ön İşlemesiz", use_container_width=True)
        c3.image(out_img, caption=f"3. Tespit ({infer_ms:.1f} ms)", use_container_width=True)

        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
            _, buf = cv2.imencode(".png", cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR))
            st.download_button("📥 Tespit Görselini İndir (PNG)", buf.tobytes(), "tespit_sonucu.png", "image/png")
        else:
            st.info("Bu güven eşiğinde nesne tespit edilmedi.")

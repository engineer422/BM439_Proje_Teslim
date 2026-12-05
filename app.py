from pathlib import Path
import time
import cv2
import gdown
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO, RTDETR

st.set_page_config(page_title="BM439 | Bitki Hastalığı Karar Destek Sistemi", page_icon="🌿", layout="wide")

WEIGHT_SOURCES = {
    "weights/best_rtdetr.pt": "1FfpKdYAmQch8gWkL9jSSvpxQXroTWvSj",
    "weights/best_yolov8n_clahe.pt": "11H9tStZ-TF_a5Hz33HTbwGFXb8pUxtCp",
}

DISEASE_ADVICE = {
    "healthy": ("Sağlıklı Yaprak", "Hastalık veya zararlı belirtisi tespit edilmedi. Rutin sulama ve dengeli gübrelemeye devam edilebilir."),
    "powdery mildew": ("Külleme Hastalığı (Fungal)", "Yaprak yüzeyinde beyaz pudramsı miselyum tabakası görülür. Hava sirkülasyonu artırılmalı, hastalıklı yapraklar budanmalı ve kükürt/sistemik fungisit uygulanmalıdır."),
    "early blight": ("Erken Yanıklık (Alternaria)", "Alt yapraklarda iç içe halkalı kahverengi lekeler oluşturur. Yaprak ıslaklığını azaltmak için damla sulama tercih edilmeli ve bakırlı preparatlar değerlendirilmelidir."),
    "late blight": ("Geç Yanıklık (Phytophthora)", "Yüksek nemde hızla yayılan su emmiş koyu lekeler yapar. Enfekte bitki artıkları uzaklaştırılmalı ve koruyucu fungisit programı başlatılmalıdır."),
    "leaf spot": ("Yaprak Lekesi Hastalığı", "Üstten sulamadan kaçınılmalı, sık dikim seyreltilmeli ve nekrotik yapraklar ortamdan temizlenmelidir."),
    "bacterial spot": ("Bakteriyel Leke Hastalığı", "Sertifikalı tohum kullanılmalı, ıslak yapraklara temas edilmemeli ve bakır bazlı koruyucu uygulama yapılmalıdır."),
    "rust": ("Pas Hastalığı", "Yaprak altında turuncu-kahverengi püstüller oluşur. Nem kontrolü sağlanmalı ve uygun fungisit ile müdahale edilmelidir."),
    "mosaic virus": ("Mozaik Virüsü", "Kimyasal tedavisi yoktur. Virüslü bitkiler sökülerek imha edilmeli ve taşıyıcı vektörlerle (yaprak biti vb.) mücadele edilmelidir."),
    "spider mites": ("Kırmızı Örümcek Zararlısı", "Yaprak altında ince ağlar ve sararma görülür. Ortam nemi dengelenmeli ve biyolojik/akisit müdahale uygulanmalıdır."),
}


def get_advice(class_name: str):
    key = class_name.lower()
    if "healthy" in key or "leaf" == key.strip():
        return DISEASE_ADVICE["healthy"]
    for pattern, info in DISEASE_ADVICE.items():
        if pattern in key:
            return info
    return (
        f"Tespit Edilen Durum: {class_name}",
        "Lezyon yoğunluğu izlenmeli; yayılım gözlenirse ilgili bitki türüne uygun lokal kültürel ve kimyasal mücadele uygulanmalıdır.",
    )


def ensure_weights() -> None:
    Path("weights").mkdir(parents=True, exist_ok=True)
    for local_path, drive_id in WEIGHT_SOURCES.items():
        target = Path(local_path)
        if not target.exists() or target.stat().st_size < 1_000_000:
            with st.spinner(f"Model ağırlığı indiriliyor: {target.name} ..."):
                gdown.download(id=drive_id, output=str(target), quiet=True)


def apply_hsv_v_clahe(image_bgr: np.ndarray, clip_limit: float = 2.0):
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    raw_contrast = float(np.std(v))
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    v_clahe = clahe.apply(v)
    new_contrast = float(np.std(v_clahe))
    gain_pct = ((new_contrast - raw_contrast) / max(raw_contrast, 1e-5)) * 100.0
    out_bgr = cv2.cvtColor(cv2.merge((h, s, v_clahe)), cv2.COLOR_HSV2BGR)
    return out_bgr, gain_pct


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


st.title("🌿 Bitki Hastalıkları ve Zararlıları Karar Destek Sistemi")
st.caption("BM439 – Bilgisayarlı Görme | HSV V-Kanalı CLAHE + YOLOv8n & RT-DETR-L")

with st.sidebar:
    st.header("⚙️ Kontrol Paneli")
    input_mode = st.radio(
        "Görüntü Kaynağı",
        ["📁 Tekli Dosya Yükle", "🗂️ Toplu Dosya Analizi", "📷 Kameradan Çek"],
    )
    run_mode = st.selectbox(
        "Çalışma Modu",
        ["Tek Model (RT-DETR-L)", "Tek Model (YOLOv8n)", "⚔️ İki Modeli Yan Yana Kıyasla"],
    )
    use_clahe = st.checkbox("HSV V-Kanalı CLAHE Uygula", value=True)
    clip_limit = st.slider("CLAHE Clip Limit", 1.0, 4.0, 2.0, 0.5, disabled=not use_clahe)
    conf_thresh = st.slider("Güven Eşiği (Confidence)", 0.10, 0.90, 0.25, 0.05)

tab_detect, tab_about = st.tabs(["🔍 Canlı Tespit & Zirai Öneri", "📊 Mimari & Deney Özeti"])

with tab_detect:
    rtdetr_path = "weights/best_rtdetr.pt"
    yolo_path = "weights/best_yolov8n_clahe.pt"

    if input_mode == "🗂️ Toplu Dosya Analizi":
        files = st.file_uploader(
            "Birden fazla yaprak görüntüsü seçin",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )
        if files:
            w_file = yolo_path if "YOLOv8n" in run_mode else rtdetr_path
            batch_records = []
            cols = st.columns(min(len(files), 3))
            for idx, f in enumerate(files):
                raw_rgb = np.array(Image.open(f).convert("RGB"))
                raw_bgr = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR)
                proc_bgr, _ = apply_hsv_v_clahe(raw_bgr, clip_limit) if use_clahe else (raw_bgr, 0.0)
                out_img, ms, rows = run_inference(w_file, proc_bgr, conf_thresh)
                cols[idx % 3].image(out_img, caption=f"{f.name} ({ms:.0f} ms)", use_container_width=True)
                if rows:
                    for r in rows:
                        batch_records.append({"Dosya": f.name, "Süre (ms)": round(ms, 1), **r})
                else:
                    batch_records.append({"Dosya": f.name, "Süre (ms)": round(ms, 1), "ID": "-", "Sınıf": "Tespit Yok", "Güven": 0.0})

            df_batch = pd.DataFrame(batch_records)
            st.dataframe(df_batch, use_container_width=True)
            st.download_button(
                "📥 Toplu Analiz Raporunu İndir (CSV)",
                df_batch.to_csv(index=False).encode("utf-8-sig"),
                "bm439_toplu_tespit_raporu.csv",
                "text/csv",
            )
    else:
        image_source = (
            st.file_uploader("Yaprak görüntüsü seçin (JPG / PNG)", type=["jpg", "jpeg", "png"])
            if input_mode == "📁 Tekli Dosya Yükle"
            else st.camera_input("Kamerayla yaprak görüntüsü çekin")
        )

        if image_source is not None:
            raw_rgb = np.array(Image.open(image_source).convert("RGB"))
            raw_bgr = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR)
            proc_bgr, contrast_gain = apply_hsv_v_clahe(raw_bgr, clip_limit) if use_clahe else (raw_bgr.copy(), 0.0)
            proc_rgb = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB)

            if run_mode == "⚔️ İki Modeli Yan Yana Kıyasla":
                rt_img, rt_ms, rt_rows = run_inference(rtdetr_path, proc_bgr, conf_thresh)
                yo_img, yo_ms, yo_rows = run_inference(yolo_path, proc_bgr, conf_thresh)

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("RT-DETR-L Süre", f"{rt_ms:.1f} ms", f"{len(rt_rows)} tespit")
                m2.metric("YOLOv8n Süre", f"{yo_ms:.1f} ms", f"{len(yo_rows)} tespit")
                m3.metric("Hız Oranı", f"{rt_ms / max(yo_ms, 0.1):.1f}x", "YOLOv8n avantajı")
                m4.metric("CLAHE Kontrast Değişimi", f"{contrast_gain:+.1f}%", "Aktif" if use_clahe else "Kapalı")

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

                all_classes = sorted({r["Sınıf"] for r in (rt_rows + yo_rows)})
                if all_classes:
                    st.subheader("🩺 Otomatik Zirai Müdahale Önerisi")
                    for cls_name in all_classes:
                        title, advice = get_advice(cls_name)
                        if "healthy" in cls_name.lower():
                            st.success(f"**{title}:** {advice}")
                        else:
                            st.warning(f"**{title} (`{cls_name}`):** {advice}")
            else:
                w_file = rtdetr_path if "RT-DETR-L" in run_mode else yolo_path
                out_img, infer_ms, rows = run_inference(w_file, proc_bgr, conf_thresh)

                m1, m2, m3 = st.columns(3)
                m1.metric("Çıkarım Süresi", f"{infer_ms:.1f} ms")
                m2.metric("Tespit Sayısı", f"{len(rows)} nesne")
                m3.metric("CLAHE Kontrast Değişimi", f"{contrast_gain:+.1f}%", "Aktif" if use_clahe else "Kapalı")

                c1, c2, c3 = st.columns(3)
                c1.image(raw_rgb, caption="1. Ham Görüntü", use_container_width=True)
                c2.image(proc_rgb, caption="2. CLAHE Ön İşleme" if use_clahe else "2. Ön İşlemesiz", use_container_width=True)
                c3.image(out_img, caption=f"3. Tespit ({infer_ms:.1f} ms)", use_container_width=True)

                if rows:
                    st.dataframe(pd.DataFrame(rows), use_container_width=True)
                    for cls_name in sorted({r["Sınıf"] for r in rows}):
                        title, advice = get_advice(cls_name)
                        if "healthy" in cls_name.lower():
                            st.success(f"**{title}:** {advice}")
                        else:
                            st.warning(f"**{title} (`{cls_name}`):** {advice}")

                    _, buf = cv2.imencode(".png", cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR))
                    st.download_button("📥 Tespit Görselini İndir (PNG)", buf.tobytes(), "tespit_sonucu.png", "image/png")
                else:
                    st.info("Bu güven eşiğinde nesne tespit edilmedi.")

with tab_about:
    st.subheader("Proje Özeti ve Mimari Karşılaştırma")
    st.markdown("""
    - **Ön İşleme Hattı:** RGB görüntüler HSV renk uzayına dönüştürülerek yalnızca parlaklık (**V**) kanalına CLAHE (`tileGridSize=(8,8)`) uygulanmış, böylece yaprak pigment rengi (Hue) korunurken gölge altındaki lezyon kontrastı artırılmıştır.
    - **RT-DETR-L:** Hibrit CNN + Vision Transformer mimarisi ile küçük ve dağınık yaprak lezyonlarında yüksek doğruluk sunar.
    - **YOLOv8n:** Hafif tek aşamalı CNN mimarisi ile düşük gecikmeli mobil ve İHA (drone) saha taramaları için optimize edilmiştir.
    """)
    st.table(pd.DataFrame([
        {"Model": "YOLOv8n (CLAHE)", "Mimari": "Tek Aşamalı CNN", "Kullanım Senaryosu": "Gerçek Zamanlı İHA / Mobil Tarama"},
        {"Model": "RT-DETR-L (CLAHE)", "Mimari": "Hibrit Transformer", "Kullanım Senaryosu": "Yüksek Hassasiyetli Sera / Uzman Analizi"},
    ]))

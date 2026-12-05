import io
from pathlib import Path
import time
import zipfile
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


def is_healthy_label(class_name: str) -> bool:
    key = class_name.lower().strip()
    return ("healthy" in key) or (key == "leaf") or key.endswith(" leaf")


def get_advice(class_name: str):
    if is_healthy_label(class_name):
        return DISEASE_ADVICE["healthy"]
    key = class_name.lower()
    for pattern, info in DISEASE_ADVICE.items():
        if pattern in key:
            return info
    return (
        f"Tespit Edilen Durum: {class_name}",
        "Lezyon yoğunluğu izlenmeli; yayılım gözlenirse ilgili bitki türüne uygun lokal kültürel ve kimyasal mücadele uygulanmalıdır.",
    )


def render_ordered_advice(records):
    ordered_map = {}
    for rec in records:
        cls_name = rec.get("Sınıf")
        if not cls_name or cls_name == "Tespit Yok":
            continue
        source_tag = rec.get("Kaynak", "")
        if cls_name not in ordered_map:
            ordered_map[cls_name] = []
        if source_tag and source_tag not in ordered_map[cls_name]:
            ordered_map[cls_name].append(source_tag)

    if not ordered_map:
        return

    st.subheader("🩺 Otomatik Zirai Müdahale Önerisi (Görsel Sırasına Göre)")
    for cls_name, sources in ordered_map.items():
        title, advice = get_advice(cls_name)
        where_txt = f" — 📍 **Tespit Edilen Yer:** {', '.join(sources)}" if sources else ""
        if is_healthy_label(cls_name):
            st.success(f"**{title} (`{cls_name}`)**{where_txt}\n\n{advice}")
        else:
            st.warning(f"**{title} (`{cls_name}`)**{where_txt}\n\n{advice}")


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


def run_inference(weight_path: str, img_bgr: np.ndarray, conf: float, iou: float):
    detector = load_detector(weight_path)
    img_h, img_w = img_bgr.shape[:2]
    total_area = max(float(img_h * img_w), 1.0)

    t0 = time.perf_counter()
    results = detector.predict(source=img_bgr, imgsz=640, conf=conf, iou=iou, verbose=False)
    infer_ms = (time.perf_counter() - t0) * 1000.0
    plotted_rgb = cv2.cvtColor(results[0].plot(), cv2.COLOR_BGR2RGB)

    rows = []
    diseased_mask = np.zeros((img_h, img_w), dtype=np.uint8)

    if results[0].boxes is not None:
        for b in results[0].boxes:
            cls_id = int(b.cls.item())
            cls_name = detector.names.get(cls_id, str(cls_id))
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
            ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
            ix2, iy2 = min(img_w, int(round(x2))), min(img_h, int(round(y2)))

            healthy = is_healthy_label(cls_name)
            if not healthy and ix2 > ix1 and iy2 > iy1:
                diseased_mask[iy1:iy2, ix1:ix2] = 1

            box_area_pct = ((max(0.0, x2 - x1) * max(0.0, y2 - y1)) / total_area) * 100.0
            rows.append({
                "ID": cls_id,
                "Sınıf": cls_name,
                "Durum": "Sağlıklı" if healthy else "Hastalıklı / Zararlı",
                "Güven": round(float(b.conf.item()), 4),
                "Alan (%)": round(min(box_area_pct, 100.0), 2),
                "Kutu [x1,y1,x2,y2]": f"[{ix1}, {iy1}, {ix2}, {iy2}]",
            })

    union_diseased_pct = round((float(np.count_nonzero(diseased_mask)) / total_area) * 100.0, 1)
    return plotted_rgb, infer_ms, rows, union_diseased_pct


def classify_severity(rows, union_diseased_pct: float):
    if not rows:
        return "⚪ Tespit Yok"
    diseased = [r for r in rows if r["Durum"] != "Sağlıklı"]
    if not diseased:
        return "🟢 Sağlıklı"
    if len(diseased) >= 3 or union_diseased_pct >= 25.0:
        return f"🔴 Yüksek Şiddet ({len(diseased)} lezyon, %{union_diseased_pct:.1f} alan)"
    return f"🟡 Orta/Düşük Şiddet ({len(diseased)} lezyon, %{union_diseased_pct:.1f} alan)"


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
    iou_thresh = st.slider("Kutu Çakışma Eşiği (IoU)", 0.20, 0.90, 0.45, 0.05)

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
            models_to_run = (
                [("RT-DETR-L", rtdetr_path), ("YOLOv8n", yolo_path)]
                if run_mode == "⚔️ İki Modeli Yan Yana Kıyasla"
                else [("YOLOv8n", yolo_path) if "YOLOv8n" in run_mode else ("RT-DETR-L", rtdetr_path)]
            )

            batch_records = []
            image_summary = []
            zip_buffer = io.BytesIO()

            with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
                for model_label, w_file in models_to_run:
                    st.subheader(f"📌 {model_label} Toplu Sonuçları ({len(files)} Görüntü)")
                    cols = st.columns(min(len(files), 3))
                    for idx, f in enumerate(files, start=1):
                        raw_rgb = np.array(Image.open(f).convert("RGB"))
                        raw_bgr = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR)
                        proc_bgr, _ = apply_hsv_v_clahe(raw_bgr, clip_limit) if use_clahe else (raw_bgr, 0.0)
                        out_img, ms, rows, union_pct = run_inference(w_file, proc_bgr, conf_thresh, iou_thresh)

                        severity = classify_severity(rows, union_pct)
                        tag = f"Görsel #{idx} ({f.name})"
                        cols[(idx - 1) % 3].image(
                            out_img,
                            caption=f"#{idx} | {f.name} | {len(rows)} nesne | {ms:.0f} ms\n{severity}",
                            use_container_width=True,
                        )

                        _, png_buf = cv2.imencode(".png", cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR))
                        zf.writestr(f"{model_label}_Gorsel_{idx}_{Path(f.name).stem}_tespit.png", png_buf.tobytes())

                        image_summary.append({
                            "Sıra": f"#{idx}",
                            "Model": model_label,
                            "Dosya": f.name,
                            "Nesne Sayısı": len(rows),
                            "Tespit Edilenler": ", ".join([r["Sınıf"] for r in rows]) if rows else "Tespit Yok",
                            "Durum Özeti": severity,
                            "Süre (ms)": round(ms, 1),
                        })

                        if rows:
                            for r in rows:
                                batch_records.append({
                                    "Sıra": f"#{idx}",
                                    "Model": model_label,
                                    "Dosya": f.name,
                                    "Kaynak": f"{tag} [{model_label}]",
                                    "Süre (ms)": round(ms, 1),
                                    **r,
                                })
                        else:
                            batch_records.append({
                                "Sıra": f"#{idx}",
                                "Model": model_label,
                                "Dosya": f.name,
                                "Kaynak": f"{tag} [{model_label}]",
                                "Süre (ms)": round(ms, 1),
                                "ID": "-",
                                "Sınıf": "Tespit Yok",
                                "Durum": "Belirsiz",
                                "Güven": 0.0,
                                "Alan (%)": 0.0,
                                "Kutu [x1,y1,x2,y2]": "-",
                            })

            df_batch = pd.DataFrame(batch_records)
            df_valid = df_batch[df_batch["Sınıf"] != "Tespit Yok"]

            total_objs = len(df_valid)
            diseased_objs = int((df_valid["Durum"] != "Sağlıklı").sum()) if total_objs else 0
            healthy_objs = int((df_valid["Durum"] == "Sağlıklı").sum()) if total_objs else 0
            avg_conf = float(df_valid["Güven"].mean()) if total_objs else 0.0
            avg_ms = float(pd.DataFrame(image_summary)["Süre (ms)"].mean())
            top_class = df_valid["Sınıf"].mode().iloc[0] if total_objs else "Yok"

            st.divider()
            st.subheader("📊 Toplu Analiz Özet İstatistikleri")
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Toplam Görüntü", f"{len(files)} adet")
            k2.metric("Toplam Tespit Edilen Nesne", f"{total_objs} nesne", f"{diseased_objs} hastalıklı / {healthy_objs} sağlıklı")
            k3.metric("En Baskın Sınıf", top_class)
            k4.metric("Ortalama Güven Skoru", f"{avg_conf:.2%}")
            k5.metric("Ort. Çıkarım Süresi", f"{avg_ms:.1f} ms")

            if total_objs > 0:
                st.subheader("📈 Sınıf Bazlı Nesne Dağılımı")
                st.bar_chart(df_valid["Sınıf"].value_counts())

            st.subheader("🖼️ Görüntü Bazlı Özet Tablosu (#1'den Başlayarak Sıralı)")
            st.dataframe(pd.DataFrame(image_summary), use_container_width=True)

            st.subheader("📋 Detaylı Nesne & Koordinat Tablosu")
            st.dataframe(df_batch.drop(columns=["Kaynak"]), use_container_width=True)

            render_ordered_advice(batch_records)

            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "📥 Detaylı Sonuç Tablosunu İndir (CSV)",
                    df_batch.drop(columns=["Kaynak"]).to_csv(index=False).encode("utf-8-sig"),
                    "bm439_toplu_tespit_raporu.csv",
                    "text/csv",
                    use_container_width=True,
                )
            with d2:
                st.download_button(
                    "📦 Tüm İşlenmiş Görselleri İndir (ZIP)",
                    zip_buffer.getvalue(),
                    "bm439_toplu_tespit_gorselleri.zip",
                    "application/zip",
                    use_container_width=True,
                )

    else:
        image_source = (
            st.file_uploader("Yaprak görüntüsü seçin (JPG / PNG)", type=["jpg", "jpeg", "png"])
            if input_mode == "📁 Tekli Dosya Yükle"
            else st.camera_input("Kamerayla yaprak görünt

# BM439 Bitki Hastalığı Tespiti Projesi

- Veri seti: 41 sınıf, `data.yaml` içinde göreceli yollar kullanılmıştır.
- Karşılaştırılan modeller: `YOLOv8m (HSV-CLAHE)`, `Tarim_Projesi_Esas_Baseline`, `RT-DETR-L (Ham RGB)`.
- Eşik seçimi yalnızca `valid` F1 eğrisi üzerinden yapılır; `test` nihai değerlendirme ve duyarlılık analizi içindir.

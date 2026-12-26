# Havacılık Kazalarında Ölümcül Sonuç Tahmini (Hibrit ML + NLP)

Amerikan Ulusal Taşımacılık Güvenlik Kurulu (**NTSB**) havacılık kaza veritabanı kullanılarak, yapısal kaza değişkenleri ile kaza raporlarındaki serbest metin anlatılarını (`ProbableCause`) birleştiren **hibrit bir Makine Öğrenmesi (ML) ve Doğal Dil İşleme (NLP)** sınıflandırma çalışmasıdır.

Çalışmanın amacı, havacılık güvenliği alanında **ölümcül (`Fatal`)** ve **ölümcül olmayan (`Non-Fatal`)** kaza sonuçlarını yüksek doğruluk ve açıklanabilirlikle tahmin etmektir.

---

## Öne Çıkan Sonuçlar

En yüksek performans, yapısal özellikler ile **`sentence-transformers/all-MiniLM-L6-v2`** cümle gömme (embedding) temsillerini birleştiren **`Struct+Emb LightGBM`** modelinde elde edilmiştir:

| Metrik | Skor |
|---|---|
| **Accuracy** | `0.8215` |
| **Macro F1** | `0.8205` |
| **ROC-AUC** | `0.8952` |
| **PR-AUC** | `0.8813` |
| **Fatal Recall** | `0.8122` |
| **F1 (Fatal)** | `0.8068` |

---

## Veri Seti ve Özellik Mühendisliği

- **Kaynak:** NTSB Havacılık Kaza Veritabanı (`aviation_data.csv`)
- **Ham veri boyutu:** `42.863` kayıt × `38` sütun (boş sütunlar çıkarıldıktan sonra `36` sütun)
- **Etiketli veri (ikili sınıflandırma):** `19.555` kayıt (`HighestInjuryLevel` üzerinden)
  - Ölümcül (`Fatal` = 1): `8.969`
  - Ölümcül olmayan (`Minor` / `Serious` = 0): `10.586`
  - Sınıf dengesizliği oranı: `1.18:1`
- **Eğitim / Test ayrımı:** `15.644` eğitim / `3.911` test (stratified, Fatal oranı her iki sette `0.459`)
- **Öznitelikler:**
  - **Yapısal özellikler:** 10 adet yapısal kaza değişkeni
  - **TF-IDF:** Kelime tabanlı (`5.000` boyut) ve karakter tabanlı (`3.000` boyut) temsiller
  - **Yoğun metin temsili:** `sentence-transformers/all-MiniLM-L6-v2` (`384` boyutlu embedding)

---

## Model Karşılaştırma Tablosu

| Model | Accuracy | Precision | Recall | F1 | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Struct+Emb LightGBM** | **0.8215** | 0.8014 | **0.8122** | **0.8068** | **0.8205** | **0.8952** |
| Stacking Ensemble (TF-IDF) | 0.7929 | 0.7614 | 0.7988 | 0.7797 | 0.7921 | 0.8560 |
| Optuna-Tuned LightGBM (GPU) | 0.7919 | 0.7606 | 0.7971 | 0.7784 | 0.7911 | 0.8534 |
| DistilBERT | 0.7896 | 0.7640 | 0.7832 | 0.7735 | 0.7885 | 0.8570 |
| TF-IDF + XGBoost | 0.7865 | 0.7566 | 0.7882 | 0.7720 | 0.7856 | 0.8554 |
| TF-IDF + LightGBM | 0.7855 | 0.7539 | 0.7904 | 0.7717 | 0.7847 | 0.8538 |
| CatBoost (Structured) | 0.7842 | 0.8041 | 0.7001 | 0.7485 | 0.7798 | 0.8264 |
| Random Forest (Structured) | 0.7832 | 0.8096 | 0.6895 | 0.7447 | 0.7781 | 0.8222 |
| LightGBM (Structured) | 0.7801 | 0.7956 | 0.7007 | 0.7451 | 0.7759 | 0.8159 |
| XGBoost (Structured) | 0.7729 | 0.7831 | 0.6984 | 0.7384 | 0.7689 | 0.8183 |
| MiniLM + XGBoost | 0.7704 | 0.7497 | 0.7497 | 0.7497 | 0.7688 | 0.8415 |
| LR (Structured) | 0.7640 | 0.7786 | 0.6784 | 0.7251 | 0.7592 | 0.8009 |

> *Not:* Notebook deneyinde `microsoft/deberta-v3-small` GPU ortamında bir hata nedeniyle tamamlanamamıştır. `Struct+Emb LightGBM` ayrıca `0.8813` PR-AUC değerine ulaşmıştır.

---

## Araştırma Adımları

1. **Keşifçi Veri Analizi (EDA):** Eksik veri analizi, sınıf dağılımı, korelasyon ve Cramér's V analizi
2. **NLP Metin Analizi:** Token dağılımı, kelime sıklıkları, Fatal vs Non-Fatal kelime bulutları, bigram/trigram analizi
3. **Sınıf Dengesizliği Karşılaştırması:** `No Resampling`, `class_weight='balanced'`, `SMOTE`, `Borderline-SMOTE`, `ADASYN` (ve rapor kapsamında `SMOTEENN`)
4. **Modelleme:** Yapısal taban modeller → Hibrit NLP+ML (TF-IDF, MiniLM, Stacking) → Derin Öğrenme (`DistilBERT`) → Optuna hiperparametre optimizasyonu
5. **Açıklanabilir Yapay Zekâ (XAI):** **SHAP** analizi ile karar etkileri (`AirCraftDamage`, `WeatherCondition`, `Latitude`, `Longitude`, `FAR`, `Scheduled` en yüksek etkili değişkenler), NLP önemli kelime analizi ve t-SNE/UMAP embedding görselleştirmesi

---

## Proje Yapısı

```text
├── aviation_accident_ml_nlp_research.ipynb   # Uçtan uca analiz, modelleme, XAI ve Optuna notebook'u
├── aviation_data.csv                         # NTSB havacılık kaza veri seti
├── havacilik_kazasi_ml_nlp_rapor.docx        # Akademik proje raporu (Türkçe + İngilizce özet)
├── paper/                                    # Literatür taramasında kullanılan makaleler
└── README.md
```

---

## Kullanılan Teknolojiler

- **Veri & ML:** Python, Pandas, NumPy, Scikit-learn, LightGBM, XGBoost, CatBoost, Imbalanced-learn
- **NLP & Transformer:** TF-IDF, `sentence-transformers` (`all-MiniLM-L6-v2`), Hugging Face Transformers (`DistilBERT`)
- **Optimizasyon & XAI:** Optuna, SHAP, t-SNE / UMAP
- **Görselleştirme:** Matplotlib, Seaborn, WordCloud

---

## Çalıştırma

Notebook'u Jupyter veya Google Colab (Transformer/GPU adımları için önerilir) ortamında açıp hücreleri sırayla çalıştırabilirsiniz:

```bash
jupyter notebook aviation_accident_ml_nlp_research.ipynb
```

---


# Q1 Seviyesinde NTSB Havacılık Kazası ML/NLP Makalesi İçin Literatür Boşluğu Analizi

**Proje bağlamı:** Makine öğrenmesi, derin öğrenme ve doğal dil işleme kullanarak NTSB havacılık kazası analizi  
**Analizin dayanağı:** `literature-analysis.md`, proje `Readme.md` dosyası ve temel havacılık ML/NLP makaleleri ile resmî veri portallarına yönelik sınırlı güncel kaynak kontrolü  
**Tarih:** 19 Mayıs 2026

---

## 1. Kaynak Bütünlüğü Notu

Literatür dosyası eleştirel okuma belgesi olarak güçlüdür; ancak makale yazımından önce düzeltilmesi gereken bir sorun vardır: Paper 1-10 için ayrıntılı incelemeler ile karşılaştırmalı kayıt tablosu aynı ilk on makaleyi tanımlamamaktadır. Örneğin ayrıntılı Paper 1 Aboulola (2024) iken, kayıt tablosunda Chairmadurai et al. (2024) yer almaktadır. Bu durum boşluk sentezini geçersiz kılmaz; ancak izlenebilirliği zayıflatır.

Aşağıdaki araştırma boşluğu analizinde öncelikle `literature-analysis.md` içindeki ayrıntılı makale incelemelerine ve nihai boşluk sentezine dayanıyorum. Daha sonra makale numaralarının, yazar adlarının ve iddiaların tamamen uyumlu olması için kayıt tablosu düzeltilmelidir.

---

## 2. Yönetici Düzeyinde Tanı

İncelenen literatür, Q1 seviyesinde bir katkı için açık bir fırsat olduğunu göstermektedir; ancak yenilik "NTSB verisine makine öğrenmesi uyguluyoruz" şeklinde konumlandırılmamalıdır. Bu iddia artık yeterince güçlü değildir. NTSB, ATSB, FAA, ASRS veya karayolu/demiryolu güvenliği veri setlerini klasik ML, LSTM modelleri, transformer mimarileri, konu modelleme, XAI ve dengesizlik yönetimi ile kullanan çok sayıda çalışma zaten vardır.

Savunulabilir Q1 düzeyindeki boşluk daha spesifiktir:

> İncelenen çalışmalar içinde NTSB yapılandırılmış alanlarını, uzun biçimli kaza inceleme anlatılarını, NLP ile türetilmiş varlıkları/konuları ve kayıtlar arası doğrulamayı birlikte kullanan; aynı zamanda hem tahmin performansını hem de açıklama güvenilirliğini değerlendiren, dış doğrulamalı, dengesizlik-duyarlı, açıklanabilir ve çok modlu bir havacılık kazası modeli sunan çalışma yoktur.

Bu nedenle en güçlü yayımlanabilir yön tek bir yeni sınıflandırıcı değildir. Aşağıdaki unsurları birleştiren bütünleşik bir ampirik çalışmadır:

1. Güncel NTSB verisi; tercihen 2008-2024 veya açıkça gerekçelendirilmiş başka bir modern dönem.
2. Anlatı NLP'si ile yapılandırılmış kaza alanlarının birlikte kullanımı.
3. Uzun bağlamlı veya alan-uyarlamalı transformer temsilleri.
4. Açık dengesizlik kıyaslaması.
5. Kayıtlar arası veya en azından zamansal dış doğrulama.
6. Kararlılık kontrolleriyle özellik düzeyi ve token düzeyi açıklanabilirlik.
7. Güvenlik yorumlanabilirliği için uzman-hizalı değerlendirme.

---

## 3. Temel Araştırma Boşlukları

| Boşluk | Literatür şu anda ne yapıyor? | Neden yetersiz? | Q1 düzeyinde fırsat |
|---|---|---|---|
| Veri entegrasyonu boşluğu | NTSB anlatıları LSTM, transformer, STM ve konu çalışmalarında; yapılandırılmış alanlar ise şiddet ve Bayes ağı çalışmalarında kullanılmaktadır. | Anlatı ve yapılandırılmış alanlar nadiren birlikte modellenmektedir; birden fazla kayıt kullanıldığında analiz çoğunlukla yalnızca yapılandırılmış veriye dayalıdır. | Yapılandırılmış alanları, uzun anlatıları, olay dizilerini, konu özelliklerini, varlık özelliklerini ve isteğe bağlı KG-türevi özellikleri birleştiren çok modlu bir NTSB hattı kurmak. |
| Genellenebilirlik boşluğu | Havacılık çalışmalarının çoğu yalnızca NTSB, yalnızca ATSB veya tek kaynaklıdır. Omrani et al. NTSB/TSB/ATSB'yi kapsar; ancak anlatı NLP'si kullanmaz. | Tek kayıt sonuçları, düzenleyiciye özgü kelime dağarcığını, raporlama geleneklerini ve alan tanımlarını öğrenmiş olabilir. | NTSB içinde zamansal doğrulama ve hedef uyumlaştırması mümkünse ASRS, ATSB veya TSB üzerinde dış doğrulama/transfer testi yapmak. |
| Yöntem boşluğu | Mevcut havacılık NLP'si word embedding + LSTM, BERT + Bi-LSTM-CRF, LDA/STM ve probable-cause üretimi için bir standart transformer içerir. | Uzun bağlamlı transformerlar, alan-uyarlamalı ön eğitim, bağlamsal konu modelleri ve LLM destekli özellik çıkarımıyla karşılaştırma sınırlıdır. | TF-IDF/LSTM/STM'yi Longformer, BigBird, DeBERTa/RoBERTa türü encoderlar, sentence-transformer embeddingleri, BERTopic ve LLM destekli NER veya özetleme ile kıyaslamak. |
| Dengesizlik boşluğu | Havacılık şiddet sınıfları dengesizdir; ancak havacılık çalışmaları dengesizlik yöntemlerini nadiren sistematik biçimde kıyaslar. ATSB çalışması VAE kullanır; karayolu çalışmaları CTGAN, yeniden örnekleme ve maliyet-duyarlı öğrenmeyi karşılaştırır. | Doğruluk odaklı değerlendirme fatal, serious veya nadir neden sınıflarındaki zayıf tespiti gizleyebilir. Sentetik veri kalitesi daha iyi sınıflandırmaya dönüşmeyebilir. | Havacılığa özgü bir dengesizlik kıyaslaması yürütmek: class weighting, focal loss, Balanced RF, tabular özellikler için SMOTE varyantları, yapılandırılmış veri için CTGAN/VAE ve cost-sensitive LightGBM/CatBoost. |
| Açıklanabilirlik boşluğu | SHAP karayolu güvenliğinde ve bir ATSB makalesinde yaygındır; ancak NTSB anlatı modelleri nadiren token düzeyi veya etkileşim düzeyi açıklama sağlar. | Güvenlik paydaşları hem yapılandırılmış risk faktörleri hem de tahminleri yönlendiren anlatı ifadeleri için açıklamalara ihtiyaç duyar. | Tabular modeller için SHAP, transformer modelleri için Integrated Gradients veya TextSHAP, yapılandırılmış özellikler için SHAP interaction values ve açıklama kararlılığı analizi birleştirmek. |
| Nedensel yorum boşluğu | XAI makaleleri SHAP ve benzeri yöntemlerin korelasyonel olduğu konusunda uyarır; ancak çok az çalışma bu uyarıyı operasyonelleştirir. | Kaza önleme kararları dikkat gerektirir: tahminsel önem otomatik olarak nedensel önem değildir. | XAI'yi nedensel kanıt değil karar desteği olarak raporlamak. Nedensel sağlamlık kontrolleri, zamansal sızıntı kontrolleri, karşı-olgusal sorgulamalar ve uzman tarafından açıklama makullüğü incelemesi eklemek. |
| Bilgi temsili boşluğu | Hazard NER ve Neo4j KG çalışması vardır; ancak şiddet tahminine bağlanmamıştır. Konu modelleme ve WCN çalışmaları betimseldir. | Çıkarılan varlıklar/konular, tahmin sinyali olmaktan çok analist odaklı artefaktlar olarak kalır. | Havacılık varlıklarının, konuların ve risk-faktörü graf özelliklerinin şiddet/neden modellerini beslediği ve tahminleri açıklamakta kullanıldığı kapalı döngü bir hat kurmak. |
| Değerlendirme boşluğu | Birçok makale rastgele train/test ayrımı, sınırlı baseline, istatistiksel test eksikliği ve sınırlı kalibrasyon/uzman değerlendirmesi kullanır. | Q1 hakemleri sızıntı, overfitting, sınıf dengesizliği ve zayıf pratik geçerliliği sorgulayacaktır. | Kronolojik bölmeler, dış testler, güven aralıkları, anlamlılık testleri, kalibrasyon metrikleri, sınıf bazlı tanılama ve havacılık uzmanı değerlendirmesi kullanmak. |

---

## 4. En Güçlü Makale Konsepti

**Önerilen çalışma başlığı**

> NTSB Anlatılarından Havacılık Kazası Şiddeti ve Muhtemel Neden Analizi İçin Açıklanabilir Kayıtlar Arası Çok Modlu Öğrenme

**Temel iddia**

Bu çalışma, yapılandırılmış havacılık kazası metadatasını uzun biçimli inceleme anlatıları, NLP ile türetilmiş risk varlıkları ve dengesizlik-duyarlı öğrenme ile birleştirerek nadir şiddet ve probable-cause modellemesini iyileştiren açıklanabilir bir çok modlu ML/NLP çerçevesi geliştirir ve doğrular.

**Neden mevcut literatürden daha güçlü?**

Yenilik tek bir algoritma değildir. Yenilik, tüm konfigürasyondur:

- NTSB anlatı metni ile yapılandırılmış alanların birlikte kullanımı.
- Yalnızca LSTM, TF-IDF, LDA veya STM yerine uzun bağlamlı transformer temsilleri.
- Tek bir yeniden örnekleme yöntemi yerine açık dengesizlik kıyaslaması.
- Tek rastgele bölme yerine zamanlar arası ve kayıtlar arası doğrulama.
- Özellik düzeyi, token düzeyi ve etkileşim düzeyi açıklamalar.
- Açıklama kararlılığı ve uzman incelemesi.

Bu kombinasyon incelenen tek bir çalışma tarafından kapsanmamaktadır.

---

## 5. Önerilen Araştırma Soruları

**RQ1 - Çok modlu değer**

NTSB yapılandırılmış alanlarını anlatıdan türetilmiş NLP özellikleriyle birleştiren modeller; kaza şiddeti, uçak hasarı, fatality veya probable-cause kategorisi tahmininde yalnızca yapılandırılmış veriye veya yalnızca metne dayalı baseline modellerden daha iyi performans gösterir mi?

**RQ2 - Uzun bağlamlı NLP**

Uzun bağlamlı veya alan-uyarlamalı transformer modelleri, uzun NTSB inceleme anlatılarında TF-IDF, LSTM, STM ve geleneksel BERT tarzı baseline modellere göre performansı artırır mı?

**RQ3 - Dengesizlik yönetimi**

Fatal, serious veya high-severity havacılık çıktılarında nadir sınıf performansı için en iyi dengesizlik stratejisi hangisidir: class weighting, focal loss, SMOTE ailesi yeniden örnekleme, CTGAN/VAE artırımı veya cost-sensitive gradient boosting?

**RQ4 - Genellenebilirlik**

NTSB verisi üzerinde eğitilen bir model sonraki NTSB yıllarında veya ATSB, TSB ya da ASRS gibi uyumlaştırılmış dış kaynaklarda değerlendirildiğinde performans ne kadar düşer?

**RQ5 - Açıklanabilirlik ve güven**

Model açıklamaları rastgele seed'ler, zamansal bölmeler ve dengesizlik yöntemleri arasında kararlı mıdır; havacılık alan uzmanları bu açıklamaları makul ve kullanışlı bulur mu?

---

## 6. Test Edilebilir Hipotezler

**H1.** Hem yapılandırılmış alanları hem de anlatı embeddinglerini kullanan çok modlu modeller, macro-F1, balanced accuracy ve nadir sınıf recall açısından tek modlu baseline modellerden daha iyi olacaktır.

**H2.** Uzun bağlamlı transformer encoderları, özellikle uzun raporlar ve bileşik arıza vakalarında, anlatı-ağırlıklı tahmin görevlerinde LSTM ve TF-IDF baseline modellerini geçecektir.

**H3.** Cost-sensitive gradient boosting güçlü bir baseline olacak ve daha düşük sentetik veri karmaşıklığına rağmen generative oversampling yöntemlerini geçebilecektir.

**H4.** Kayıtlar arası transfer performansı, NTSB içi teste kıyasla düşecektir; ancak anlatıdan türetilmiş semantik özellikler ve alan uyarlaması bu transfer farkını azaltacaktır.

**H5.** Açıklama sıralamaları dengesizlik stratejilerine göre değişecektir; kararlı açıklamalar, tek başına en yüksek doğruluğa sahip modelden gelen açıklamalara kıyasla güvenlik analizi için daha savunulabilir olacaktır.

---

## 7. Önerilen Deneysel Tasarım

### 7.1 Veri Seti Stratejisi

NTSB'nin mevcut kamu paneli 2008-2024 etrafında düzenlendiği ve 2008 sonrası vakalar için CAROL güncel sorgu yolu olduğu için tercihen **2008-2024** dönemini kapsayan güncel bir NTSB havacılık penceresi kullanılmalıdır. Daha uzun bir dönem ancak alan kullanılabilirliği ve anlatı eksiksizliği denetlenirse kullanılmalıdır.

Önerilen veri kaynakları:

- **Birincil:** NTSB aviation accident database / CAROL.
- **Zamansal dış test:** Eğitimde kullanılmayan en son kapanmış NTSB yılları.
- **İsteğe bağlı dış doğrulama:** Hedef uyumlaştırmasına bağlı olarak TSB ASIS, ATSB aviation occurrences ve ASRS anlatıları.

Önemli dahil etme kuralı:

- Probable cause içeren hedefler için yalnızca kapanmış/final raporları kullan.
- Probable cause, şiddet veya nedensel kategori tahmin edilirken probable-cause metnini girdi özelliği olarak kullanma.
- Şiddet veya hasar tahmin edilirken bilinen sızıntı alanlarından kaçın. Örneğin hedef hasar ise veya hedef hasarın mekanik olarak aşağısında yer alıyorsa, aircraft damage predictor olarak kullanılmamalıdır.

### 7.2 Hedef Değişkenler

Q1 makalesi tek bir kolay hedefe dayanmamalıdır. Önerilen hedef hiyerarşisi:

1. **Birincil hedef:** ordinal severity veya injury severity.
2. **İkincil hedefler:** aircraft damage, fatality presence, accident vs incident veya probable-cause category.
3. **İsteğe bağlı üretici hedef:** probable-cause statement generation veya evidence-grounded probable-cause summarisation.

Şiddet sınıfları seyrekse her ikisi de kullanılmalıdır:

- Karşılaştırılabilirlik için multiclass kurgu.
- Şiddet sıralamasını korumak için ordinal kurgu.

### 7.3 Özellik Kümeleri

Ablation sonuçlarının yorumlanabilir olması için açık özellik grupları kurulmalıdır:

| Özellik grubu | Örnekler |
|---|---|
| Yapılandırılmış alanlar | year, aircraft category, operation type, purpose of flight, phase of flight, weather, engine type, location, amateur-built flag |
| Anlatı metni | synopsis, full narrative, analysis narrative, factual narrative |
| Olay dizisi | mevcutsa coded event sequence alanları |
| Konu özellikleri | STM topics, BERTopic topics, contextual topic probabilities |
| Varlık özellikleri | aircraft component, weather phenomenon, human factor, maintenance action, flight phase, system failure |
| Graf özellikleri | KG degree, centrality, entity co-occurrence, risk-factor coupling |

### 7.4 Model Aileleri

Yalnızca derin öğrenme yerine katmanlı bir kıyaslama kullanılmalıdır:

| Model katmanı | Aday modeller |
|---|---|
| Klasik yapılandırılmış baseline modeller | Logistic Regression, SVM, Random Forest |
| Gradient boosting baseline modeller | XGBoost, LightGBM, CatBoost |
| Metin baseline modelleri | TF-IDF + SVM/LightGBM, word2vec/LSTM, GRU |
| Konu baseline modelleri | LDA/STM + classifier, BERTopic + classifier |
| Transformer modelleri | BERT/RoBERTa/DeBERTa, uzun raporlar için Longformer/BigBird |
| Çok modlu füzyon | Late fusion, stacking, gated fusion, tabular + text neural fusion |
| İsteğe bağlı üretici modeller | BART/T5/LongT5 tarzı seq2seq, retrieval-augmented probable-cause generation |

### 7.5 Dengesizlik Kıyaslaması

Yalnızca SMOTE kullanılmamalıdır. Şunlar karşılaştırılmalıdır:

- Class weighting.
- Neural modeller için focal loss.
- Balanced Random Forest.
- Cost-sensitive LightGBM/CatBoost.
- Random over/under-sampling.
- Yalnızca uygun düşük boyutlu tabular uzaylarda SMOTE/Borderline-SMOTE.
- Yapılandırılmış azınlık sınıfı üretimi için CTGAN veya VAE.

Yüksek boyutlu transformer embeddingleri için naive SMOTE açıkça gerekçelendirilip test edilmedikçe kullanılmamalıdır; çünkü embedding uzayında sentetik interpolasyon yanıltıcı azınlık örnekleri oluşturabilir.

### 7.6 Doğrulama Tasarımı

Asgari güvenilir tasarım:

- Kronolojik bölme; örneğin train 2008-2018, validation 2019-2020, test 2021-2024.
- Alternatif: train 2008-2019, validation 2020-2021, test 2022-2024.
- Kopya sızıntısını önlemek için accident/event ID'ye göre gruplama.
- Bootstrap yeniden örnekleme ile güven aralıkları raporlama.
- Temel model karşılaştırmaları için istatistiksel karşılaştırma testleri kullanma.
- Hedef eşlemesi mümkünse dış doğrulama deneyi ekleme.

Tek bir rastgele 80/20 veya 90/10 bölme ana kanıt olarak kullanılmamalıdır. Bu tasarım güvenlik-kritik bir Q1 başvurusu için fazla zayıftır.

### 7.7 Metrikler

Nadir sınıf performansını görünür kılan metrikler kullanılmalıdır:

- Macro-F1.
- Balanced accuracy.
- Sınıf bazlı precision, recall ve F1.
- G-mean.
- Nadir severe/fatal sınıflar için PR-AUC.
- Matthews correlation coefficient.
- Sıralı şiddet için ordinal MAE veya quadratic weighted kappa.
- Kalibrasyon metrikleri: Brier score ve expected calibration error.
- Operation type, aircraft category ve year bazında confusion matrix.

Üretim görevi için:

- Otomatik metrikler olarak BERTScore, ROUGE, BLEU.
- Uzman puanlamalı faithfulness, completeness, harmful omission ve usefulness.
- RAG kullanılıyorsa retrieval-grounded factuality kontrolleri.

---

## 8. Açıklanabilirlik Planı

Yayımlanabilir bir XAI bölümü tek bir SHAP grafiğinden fazlasını içermelidir.

Önerilen açıklama katmanları:

1. **Global yapılandırılmış açıklamalar:** LightGBM/CatBoost ve çok modlu füzyon çıktıları için SHAP summary plotları.
2. **Yerel yapılandırılmış açıklamalar:** severe/fatal tahminler için kaza bazlı SHAP waterfall plotları.
3. **Metin açıklamaları:** Integrated Gradients, dikkatli kullanılmak üzere attention rollout veya TextSHAP tarzı token attribution.
4. **Etkileşim analizi:** phase of flight, weather, aircraft category, operation type ve pilot/maintenance göstergeleri gibi temel yapılandırılmış değişkenler için SHAP interaction values.
5. **Kararlılık analizi:** seed'ler, zamansal bölmeler ve dengesizlik yöntemleri arasında en önemli özelliklerin rank-correlation analizi.
6. **Uzman incelemesi:** Havacılık alan uzmanlarının açıklamaların makul kaza faktörlerini belirleyip belirlemediğini ve önemli bir faktörün eksik olup olmadığını değerlendirmesi.

Kritik ifade kullanımı:

- SHAP, attention ve token attribution; nedensel kanıt olarak değil, model davranışına ilişkin açıklayıcı kanıt olarak tanımlanmalıdır.
- Karşı-olgusal örnekler dikkatle kullanılmalı ve imkânsız havacılık senaryolarından kaçınılmalıdır.

---

## 9. Q1 Makalesi İçin Uygun Katkı İfadesi

Güçlü bir makale dört katkı iddia edebilir:

1. **Çok modlu havacılık güvenliği modellemesi:** Yapılandırılmış metadata, uzun anlatılar, NLP ile türetilmiş konular/varlıklar ve isteğe bağlı graf özelliklerini birleştiren bütünleşik bir NTSB hattı.
2. **Havacılığa özgü dengesizlik kıyaslaması:** Nadir havacılık şiddet çıktıları için cost-sensitive, resampling ve generative augmentation yöntemlerinin sistematik karşılaştırması.
3. **Zamanlar arası ve kayıtlar arası doğrulama:** NTSB üzerinde eğitilen modellerin zaman içinde ve farklı düzenleyici/raporlama bağlamlarında genellenip genellenmediğine dair kanıt.
4. **Sağlam açıklanabilirlik:** Etkileşim, kararlılık ve uzman-makullüğü değerlendirmesiyle birlikte özellik düzeyi ve token düzeyi açıklamalar.

Bu katkı kümesi, yalnızca "transformer kullanma" veya "SHAP kullanma" üzerinden yenilik iddia etmekten daha savunulabilirdir.

---

## 10. Asgari Uygulanabilir Q1 Çalışması ve İddialı Çalışma

### Asgari uygulanabilir Q1 çalışması

Kapsam kontrol edilmek zorundaysa şu tasarım kullanılabilir:

- NTSB 2008-2024.
- Hedef: ordinal injury severity veya fatality/serious severity.
- Modeller: LightGBM/CatBoost, TF-IDF + SVM, LSTM, Longformer, multimodal late fusion.
- Dengesizlik: class weights, focal loss, Balanced RF, cost-sensitive LightGBM, uygun olduğunda SMOTE/CTGAN/VAE.
- Doğrulama: kronolojik bölme ve bootstrap güven aralıkları.
- XAI: SHAP + Integrated Gradients + açıklama kararlılığı.

### İddialı Q1 çalışması

Zaman ve veri erişimi izin verirse:

- ATSB ve TSB dış doğrulaması ekle.
- ASRS'i doğrudan severity test verisi yerine pretraining veya domain-adaptation corpus olarak ekle; çünkü ASRS gönüllü bir sistemdir ve aynı hedef etiketleri paylaşmayabilir.
- Hazard NER ve knowledge graph ekle.
- Açıklamalar ve üretilen probable-cause özetleri için uzman değerlendirmesi ekle.
- Kod, şema ve yeniden üretilebilir ön işleme scriptlerini yayımla.

---

## 11. Hakemlerin Sorgulayacağı Riskler

| Risk | Neden önemli? | Azaltma yöntemi |
|---|---|---|
| Veri sızıntısı | Kaza raporları hedefi doğrudan kodlayan alanlar içerebilir. | Bir leakage audit table oluştur ve target-proxy alanları dışla. |
| Dengesiz sınıflar | Yüksek doğruluk zayıf severe/fatal recall değerlerini gizleyebilir. | Macro-F1, balanced accuracy, G-mean, PR-AUC ve sınıf bazlı tanılama kullan. |
| Zayıf doğrulama | Rastgele bölmeler zamansal güvenlik verisinde performansı şişirir. | Kronolojik test ve mümkünse dış doğrulama kullan. |
| Aşırı XAI iddiası | SHAP ve attention nedenselliği kanıtlamaz. | Dikkatli ifade kullan, kararlılık analizi ve uzman incelemesi ekle. |
| Kayıt heterojenliği | NTSB, ATSB, TSB ve ASRS tanımlar ve raporlama teşvikleri bakımından farklıdır. | Uyumlaştırılmış hedefler, alan uyarlaması ve kaynak içi/kaynaklar arası sonuçları ayrı raporla. |
| Uzun belge kırpma | BERT tarzı 512-token sınırları nedensel ayrıntıları dışarıda bırakabilir. | Uzun bağlamlı modeller veya hiyerarşik parçalama kullan. |
| Sentetik azınlık artefaktları | CTGAN/VAE/SMOTE metrikleri yapay olarak iyileştirebilir. | Cost-sensitive baseline modellerle karşılaştır ve kalibrasyon ile dış transferi değerlendir. |

---

## 12. Nihai Önerilen Boşluk İfadesi

Literatür klasik yapılandırılmış kaza modellemesinden NLP, konu modelleme, XAI ve erken dönem transformer tabanlı probable-cause üretimine doğru ilerlemiştir. Bununla birlikte alan hâlâ uzun biçimli NTSB anlatılarını yapılandırılmış kaza metadatasıyla bütünleştiren, nadir severe çıktıları açıkça ele alan, zaman ve düzenleyici bağlamlar arasında doğrulama yapan ve tahminleri hem özellik hem de token düzeyinde açıklayan titiz bir havacılığa özgü kıyaslama çalışmasından yoksundur. Bu boşluk önemlidir; çünkü havacılık kazası raporları anlatı açısından zengin, güvenlik-kritik, dengesiz ve düzenleyiciye özgüdür. Rastgele kaynak içi bölmelerde iyi performans gösteren modeller, nadir severe vakalarda veya farklı inceleme gelenekleriyle yazılmış raporlarda başarısız olabilir.

Bu nedenle önerilen çalışma kendisini havacılık kazası şiddeti ve probable-cause analizi için açıklanabilir, dengesizlik-duyarlı, çok modlu ve dış doğrulamalı bir ML/NLP çerçevesi olarak konumlandırmalıdır. Bu çerçeve Q1 düzeyinde yenilik için yeterince spesifik, geniş bir Q1 kitlesi için yeterince kapsamlı ve incelenen 25 makaledeki zayıflıklarla doğrudan desteklenebilir niteliktedir.

---

## 13. `literature-analysis.md` Dışında Kontrol Edilen Temel Kaynaklar

- NTSB CAROL help page: https://www.ntsb.gov/Pages/carol.aspx
- NTSB Aviation Accident Database and Synopses: https://www.ntsb.gov/Pages/AviationQuery.aspx/AviationQueryHelp.aspx
- NTSB US Civil Aviation Accident Dashboard 2008-2024: https://www.ntsb.gov/safety/StatisticalReviews/Pages/CivilAviationDashboard.aspx
- NASA ASRS Database Online: https://asrs.arc.nasa.gov/search/database.html
- TSB Canada air transportation occurrence data: https://www.tsb.gc.ca/eng/stats/aviation/data-5.html
- Nanyonga et al. (2025), transformer probable-cause generation: https://www.mdpi.com/2673-3951/6/2/27
- Nanyonga, Turhan and Wild (2025), systematic review: https://www.mdpi.com/2413-4155/7/3/124
- Nanyonga et al. (2025), explainable ATSB predictions: https://www.mdpi.com/2226-4310/12/3/223
- Zhang, Srinivasan and Mahadevan (2021), NTSB LSTM prognosis: https://research.polyu.edu.hk/en/publications/sequential-deep-learning-from-ntsb-reports-for-aviation-safety-pr/
- Rose et al. (2022), STM on ASRS and NTSB: https://ideas.repec.org/a/eee/reensy/v224y2022ics0951832022001776.html

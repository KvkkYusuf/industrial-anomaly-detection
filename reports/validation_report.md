# Endüstriyel Anomali Tespit — Teslim Öncesi Kabul Raporu

**Tarih:** 30.12.2026  
**Öğrenci:** Yusuf Emin Kavak  
**Durum:** Yerel teslim adayı; GitHub yüklemesi için öğrenci onayı bekleniyor.

## Puanlama kriterleri izlenebilirliği

Bu tablo tamamlanan teknik gereksinimleri gösterir; öğretim elemanı adına puan garantisi vermez.

| Quiz bölümü | Puan ağırlığı | Kanıt | Durum |
|---|---:|---|---|
| Veri seti | 10 | factory_dataset.csv: 1.650 satır, 11 sütun, 5×30 arıza, 8 arşiv | Tamamlandı |
| Ön işleme | 10 | preprocess.py, split_manifest.csv: 1050/150/450; scaler yalnızca eğitim | Tamamlandı |
| Mimari | 15 | model.py, model_summary.txt: 6–64–32–16–3–16–32–64–6, 6.217 parametre | Tamamlandı |
| Kayıp deneyleri | 20 | training_console.log, training_history.csv, results.csv: üç bağımsız 20 epoch, Adam, 0.001, batch 32 | Tamamlandı |
| Anomali tespiti | 10 | validation_scores.csv, config.json: üç ayrı %95 eşik, ortak MSE | Tamamlandı |
| Performans | 10 | results.csv, 7 grafik, 3 confusion matrix | Tamamlandı |
| Sistem doğrulaması | 10 | scenario_results.csv: 8/8 başarılı | Tamamlandı |
| Model kayıt/yükleme | 10 | .keras, joblib, config, predict.py ve reload_check.json: 450/450 eşleşme | Tamamlandı |
| Teknik değerlendirme/GitHub | 5 | README: 7 cevap; AI_LOG, çalışır paket | Yerel olarak hazır, yükleme onay bekliyor |

## Gerçek deney

| Model | Ortak doğrulama MSE | Eşik | Accuracy | Precision | Recall | F1 | Test MSE | Test MAE | Süre (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MSE | 0.478557 | 1.021355 | 93.56% | 87.58% | 94.00% | 90.68% | 1.585893 | 0.851421 | 6.328 |
| MAE | 0.538008 | 1.024886 | 85.33% | 87.50% | 65.33% | 74.81% | 1.636001 | 0.692643 | 6.055 |
| Huber | 0.477777 | 1.099814 | 93.33% | 89.47% | 90.67% | 90.07% | 1.586017 | 0.830113 | 6.664 |

Seçilen Huber modeli quiz'in model seçim kuralını karşılar; MSE test F1'inde az farkla daha iyi olmasına rağmen test verisi seçim için kullanılmadı. Huber 136/150 anomaliyi ve 284/300 normal kaydı doğru sınıflandırdı. 14 kaçırılan anomalinin 12'si aşırı akım senaryosundadır. Bu durum gizlenmemiş, arıza türü analizi CSV olarak eklenmiştir.

## Doğrulama

- 8 zorunlu senaryo başarılı.
- Kaydetme öncesi ve yeniden yükleme sonrası skor/tahmin: 450/450 aynı.
- Maksimum mutlak yeniden oluşturma ve skor farkı: 0.0.
- Scaler ve eşik birebir korundu; 10 tekil API tahmini de eşleşti.
- 33 otomatik test geçti; bağımsız temiz Python 3.12 sanal ortamında 33/33, 30.34 saniye, uyarısız.
- Temiz ortamda bağımlılık kontrolü: No broken requirements found.
- Son kaynak sürümü temiz ortamda üç modeli yeniden eğitti; eğitim süresi dışındaki tüm metrikler aynı, dokuz CSV/JSON dosyası byte düzeyinde aynı. Kanıt: reproducibility_check.json ve reproduction_console.log.

## Sınırlamalar ve teslim sorumluluğu

- Sentetik veri ve tek sabit tohum; gerçek fabrika genellemesi doğrulanmadı.
- Windows/macOS üzerinde doğrudan test edilmedi; ayrı Linux Python 3.12 ortamında doğrulandı.
- Model seçim metriği doğrulama MSE'sidir; MSE modelinin test F1 üstünlüğü saklanmamıştır.
- AI_LOG yalnızca gerçekleşen yapay zekâ işlemlerini kaydeder; öğrenci varsa kendi düzenlemelerini ve gözlemlerini eklemelidir.
- GitHub yüklemesi ve Classroom teslimi yapılmadı.

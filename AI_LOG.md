# Yapay zekâ kullanım ve doğrulama günlüğü

**Tarih:** 30 Aralık 2026  
**Proje:** Endüstriyel Anomali Tespit Sistemi  
**Araç:** ChatGPT (Rafık), yerel Python çalışma ortamı

## Kapsam ve kullanım

Öğrenci quiz PDF'sinin analizini, geliştirme planını ve planın onayından sonra kodlama + gerçek eğitim + testleri istedi. PDF yapay zekâ kullanımına izin vermektedir. Kodlar yapay zekâ desteğiyle oluşturuldu; bu belgede öğrencinin şahsen gerçekleştirmediği düzenlemeler öğrenciye atfedilmez.

## Yapılan düzenlemeler ve karşılaşılan sorunlar

| Konu | Düzenleme / karar | Doğrulama |
|---|---|---|
| Arşiv tabloları | Sekiz arşiv metni veri setinde korundu; içerik yürütülmedi. | Sütun şeması ve arşiv kapsamı test edildi. |
| Veri üretimi | Beş senaryo, her biri 30 kayıt; gerçek veri olarak sunulmadı. | Sayı, aralık, tek anormal sensör ve deterministik CSV testleri. |
| Veri sızıntısı | Normal kayıtlar ayrıldı; scaler yalnızca 1050 eğitim normal verisine fit edildi. | Bölme, kesişim ve scaler istatistikleri test edildi. |
| Parametre sayısı | İlk plan gösteriminde tutarsız sayı vardı; katman hesapları ile 6.217 olarak düzeltildi. | Matematiksel hesap, count_params ve Keras model.summary. |
| Eğitim ortamı | Başlangıçta TensorFlow/Keras ve pytest kurulu değildi. Paketler kuruldu. | Gerçek Keras model.fit çıktıları ve sürüm kaydı. |
| Adil karşılaştırma | Başlangıç ağırlıkları kopyalandı; her model ayrı Adam optimizer ile aynı batch sırasını kullandı. | SHA-256 ve 660 iterasyon/model kontrolü. |
| Eşik ve model seçimi | Üç kayıp ölçeği farklı olduğundan ortak MSE skoruna göre ayrı eşik ve Huber seçimi yapıldı. | Doğrulama skorlarından yeniden hesaplama. |
| Tahmin hattı | Model girişine sadece sensörler alındı; Türkçe hata mesajları eklendi. | Sekiz quiz senaryosu, ek geçersiz giriş testleri. |
| Sayısal taşma | Büyük sonlu değer için karşılaştırmada NumPy float32 taşma uyarısı görüldü; sınır Python float'a dönüştürüldü. | Geçersiz büyük değer testi tekrar çalıştırıldı. |
| Keras batch sırası | Keras, tf.data kullanıldığında varsayılan shuffle=True ayarını yok saydığına dair uyarı verdi. Veri bölmesi zaten sabit sıra ile karıştırılmıştı; son kaynakta shuffle=False açıkça belirtildi. | İlk eğitimin logu saklandı; batch sırası değişmedi. |
| Platform | Eğitim raporundaki TensorFlow sürümü dağıtım adı yerine tf.__version__ ile taşınabilir hale getirildi. | Paket sürümü raporu ve kurulum kontrolü. |
| Kayıt sonrası tahmin | Keras formatı, scaler ve config gerçek modelden kaydedildi. | 450 skor ve sınıfın, 10 tekil API çağrısının eşleşmesi. |

## Kanıtlar

- reports/training_console.log — gerçek eğitim konsolu, 3×20 epoch.
- reports/training_history.csv — her epoch eğitim ve doğrulama kayıpları.
- reports/model_summary.txt — gerçek Keras katman özeti.
- results.csv — üç modelin metrikleri, ayrı eşikleri, süreleri ve başlangıç ağırlık hash'i.
- reports/validation_scores.csv ve reports/test_predictions.csv — kayıt bazlı skorlar.
- reports/scenario_results.csv — sekiz zorunlu senaryonun beklenen ve gerçekleşen sonuçları.
- reports/reload_check.json ve reports/reload_predictions.csv — yeniden yükleme doğrulaması.
- reports/pytest_output.txt — temiz Python 3.12 sanal ortamında 33 test, tamamı başarılı; 30.34 sn.
- reports/clean_pip_check.txt — temiz ortam bağımlılık kontrolü.
- reports/reproducibility_check.json ve reports/reproduction_console.log — son kaynakla temiz ortamda yeniden eğitim; süre dışında tüm metrikler aynı, CSV/JSON dosyaları byte düzeyinde aynı.
- reports/cli_normal.json, reports/cli_anomaly.json, reports/cli_invalid.txt — bağımsız tahmin komutlarının çıktıları.

## Öğrenciye teslim öncesi doğrulama notu

Öğrencinin kodu incelemesi, kendi bilgisayarında kurması ve örnek tahminleri çalıştırması önerilir. Quiz öğrencinin **kendi** düzenlemelerini ve deneyimini istemektedir; varsa bizzat yaptığı değişiklikleri, yaşadığı sorunları ve kendi doğrulama çıktısını bu bölümün altına eklemelidir. Yapılmamış bir öğrenci işlemi veya gözlem burada uydurulmamıştır.

GitHub yüklemesi veya Google Classroom teslimi bu aşamada yapılmadı.

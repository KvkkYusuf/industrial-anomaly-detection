# Endüstriyel Anomali Tespit Sistemi

**Bartın Üniversitesi / Bartın MYO — Uygulamalı Quiz**  
**Öğrenci:** Yusuf Emin Kavak  
**Deney:** 30 Aralık 2026 · Python 3.12 · TensorFlow/Keras · CPU

Endüstriyel makinelerde normal davranışı öğrenen 6 girişli Autoencoder. Üç bağımsız kayıp fonksiyonu deneyinin karşılaştırılması, doğrulama hatalarından eşik belirlenmesi ve kayıtlı model ile yeniden eğitim yapmadan tahmin edilmesi amaçlanmıştır. Veri seti **sentetiktir**; bu çalışma gerçek saha arızalarını güvenilir biçimde tahmin ettiğini iddia etmez.

## Sonuç özeti

- 1.650 kayıt: 1.500 normal, 150 anomalili.
- 5 farklı arıza türü, her türde 30 kayıt.
- 3 bağımsız model, 20'şer epoch, toplam 1.980 optimizer güncellemesi.
- Seçilen model: **Huber (doğrulama ortak MSE = 0.477777)**.
- Kayıtlı Huber modeli: test Accuracy %93.33, Precision %89.47, Recall %90.67, F1 %90.07.
- Zorunlu 8 sistem senaryosu: 8 başarılı.
- Kaydetme öncesi ve sonrası 450 test skorunun ve tahmin sınıfının tamamı eşleşti.

![Test performansı](graphs/model_comparison.png)

## 1. Kurulum ve kullanım

Python 3.12 önerilir. Komutları repository'nin kök dizininde çalıştırın.

```bash
python -m venv .venv
```

Windows PowerShell (aktivasyon):

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
```

Kayıtlı model ile tahmin yapmak için eğitim gerekmez:

```bash
python predict.py --file examples/normal.json
python predict.py --file examples/anomaly.json
python predict.py --file examples/invalid.json
```

İlk iki komut JSON yanıt üretir. Üçüncü komutun beklenen sonucu açıklayıcı Türkçe hata ve çıkış kodu 2'dir. Python API:

```python
from predict import Predictor
predictor = Predictor.load()
result = predictor.predict({
    "Temperature": 50, "Vibration": 0.8, "Pressure": 3.5,
    "Motor_RPM": 1400, "Current": 10, "Working_Hours": 12.5
})
print(result)
```

Deneyi baştan üretmek (mevcut CSV, model ve deney raporlarının üzerine yazar):

```bash
python main.py
python -m pytest -q
```

Ayrı, sıfırdan kurulan Linux Python 3.12 sanal ortamında kurulum ve 33 otomatik test başarıyla doğrulandı. İstenirse Linux'ta doğrulanan tam bağımlılık listesi için `requirements-lock-linux.txt` kullanılabilir. Windows/macOS doğrudan test edilmedi.

Ayrı temiz ortamda son kaynak sürümüyle üç model yeniden eğitildi: eğitim süresi dışındaki metriklerin tamamı aynı; veri seti, 60 epoch geçmişi, skorlar, eşikler ve tahminler byte düzeyinde aynı çıktı. Kanıt: `reports/reproducibility_check.json` ve `reports/reproduction_console.log`. Farklı işletim sistemi, TensorFlow sürümü veya donanımda küçük sayısal farklar ve farklı eğitim süreleri oluşabilir. README'deki sayılar teslim edilen deneyin çıktılarıdır; yeni deneyde `results.csv` esas alınmalıdır.

## 2. Veri seti oluşturma (10 puan)

`generate_dataset.py`, NumPy `default_rng(42)` ile normal sensör değerlerini aşağıdaki aralıklar arasında bağımsız uniform dağılımdan örnekler. Kaydedilen `factory_dataset.csv` dosyası 1.650 satır ve tam 11 sütun içerir. Kimlikler benzersiz kayıt numarası ve temsili makine numaralarıdır.

| Sensör | Normal aralık | Sentetik arıza aralığı |
|---|---:|---:|
| Temperature | 35–65 | 85–110 |
| Vibration | 0.1–1.5 | 2.8–5.0 |
| Pressure | 2–5 | 6.5–9 |
| Motor_RPM | 1000–1800 | 2200–2800 |
| Current | 5–15 | 22–30 |
| Working_Hours | 1–24 | Arıza üretilmedi |

Her arızada bir sensör kendi normal aralığının dışına taşır, diğer beş sensör normal aralıkta kalır. Arızalı kayıtlar da negatif olmayan sayılardır. Beş türün her biri 30 kayıt içerir. Negatif RPM ve eksik değer gibi hatalı girişler eğitim verisi değil, sistem doğrulama senaryolarıdır.

PDF'deki A-101–A-108 arşiv kayıtları `Archived_Task` sütununda orijinal metinleriyle yer alır; bakım senaryosu `Maintenance_Note` alanında belirtilir. Arşivler etiketlerden bağımsız, sekiz içeriği kapsayacak biçimde atanır. Arşiv içindeki başka projelere ait komutlar yalnızca veri olarak tutulur.

## 3. Ön işleme (10 puan)

| Veri | Normal | Anomali | Girdi X | Hedef Y |
|---|---:|---:|---|---|
| Eğitim | 1050 | 0 | (1050, 6) | (1050, 6) |
| Doğrulama | 150 | 0 | (150, 6) | (150, 6) |
| Test | 300 | 150 | (450, 6) | (450, 6) |

Normal kayıtlar sabit tohumla karıştırılır ve %70/%10/%20 oranıyla bölünür. Anomalilerin tümü yalnızca test kümesine eklenir. `StandardScaler` sadece 1050 eğitim satırında fit edilir, diğer iki kümede sadece transform uygulanır. Girdi ve hedef aynıdır: Y = X.

| Model dışı sütun | Gerekçe |
|---|---|
| Record_ID | Kayıt kimliği; sensör ölçümü değil. |
| Machine_ID | Makine kimliği; sensör davranışını doğrudan temsil etmez. |
| Is_Anomaly | Gerçek etiket; eğitimde kullanılırsa veri sızıntısı olur. Yalnızca bölmede ve test metriklerinde kullanılır. |
| Maintenance_Note | Bakım açıklaması metni, arıza ipucu/etiket sızıntısı yaratabilir. |
| Archived_Task | Önceki proje açıklaması, modelin sayısal sensör girdisi değildir. |

Kayıt bazlı bölme manifestosu `reports/split_manifest.csv` dosyasındadır.

## 4. Autoencoder mimarisi (15 puan)

```mermaid
flowchart LR
  X["6 sensör"] --> E1["64 ReLU"] --> E2["32 ReLU"] --> E3["16 ReLU"] --> B["3 ReLU"]
  B --> D1["16 ReLU"] --> D2["32 ReLU"] --> D3["64 ReLU"] --> O["6 Linear"]
```

Altı sensör girişte altı nöronla temsil edilir, hedef altı standardize edilmiş sensörü yeniden oluşturmaktır. StandardScaler negatif değerler de üretebildiği için çıkışta Linear kullanılır. Tüm gizli katmanlarda ReLU seçilmiştir; Softmax ve sınıflandırma kaybı bu görev için uygun değildir.

Dense katman parametresi = (önceki nöron sayısı + 1 bias) × yeni nöron sayısı.

| Katman | Hesap | Parametre |
|---|---|---:|
| 6 → 64 | (6+1) × 64 | 448 |
| 64 → 32 | (64+1) × 32 | 2.080 |
| 32 → 16 | (32+1) × 16 | 528 |
| 16 → 3 | (16+1) × 3 | 51 |
| 3 → 16 | (3+1) × 16 | 64 |
| 16 → 32 | (16+1) × 32 | 544 |
| 32 → 64 | (32+1) × 64 | 2.112 |
| 64 → 6 | (64+1) × 6 | 390 |
| **Toplam** | | **6.217** |

Matematiksel hesap `model.count_params()` ile doğrulanır ve gerçek Keras `model.summary()` çıktısı [reports/model_summary.txt](reports/model_summary.txt) dosyasındadır.

## 5. Kayıp fonksiyonu deneyleri (20 puan)

| Parametre | Değer |
|---|---|
| Model A | MSE |
| Model B | MAE |
| Model C | Huber, delta=1.0 |
| Optimizer | Adam (her model için yeni örnek) |
| Learning rate | 0.001 |
| Epoch | 20 |
| Batch size | 32; son batch 26 kayıt |
| Sabit tohum | 42 |

Üç model ayrı Keras nesneleridir. Başlangıç ağırlığı bir temel modelden eşit olarak kopyalanır. Üçünde de eğitim/val setleri ve önceden karıştırılmış batch sırası aynıdır; optimizer sıfır iterasyondan başlar. Ağırlıkların başlangıç SHA-256 özeti ve gerçek optimizer iterasyonları `results.csv` ile belgelendi.

| Model | Son eğitim kaybı | Son doğrulama kaybı | Eğitim süresi (s) |
|---|---:|---:|---:|
| MSE | 0.385112 | 0.478557 | 6.328 |
| MAE | 0.471427 | 0.483857 | 6.055 |
| Huber | 0.185691 | 0.224245 | 6.664 |

Kayıplar farklı matematiksel ölçeklerde olduğundan bu kayıp sütunlarını doğrudan karşılaştırıp kazanan seçmek doğru değildir. Her epoch'un gerçek değerleri `reports/training_history.csv` dosyasındadır.

![Eğitim kayıpları](graphs/training_loss.png)
![Doğrulama kayıpları](graphs/validation_loss.png)

## 6. Anomali tespiti (10 puan)

Tüm modeller için ortak skor, ölçeklendirilmiş altı sensörün yeniden oluşturma hatalarının karelerinin ortalamasıdır:

`score(x) = sum((x_i - reconstructed_i)^2) / 6`

Her modelin kendine ait eşik değeri 150 normal doğrulama kaydındaki skorların 95. yüzdeliğidir. Karar: skor eşikten **büyükse** anomali; aksi halde normal. En başarılı model, aynı doğrulama skorlarının ortalaması en düşük olana göre seçilir. Test verisi eğitim, eşik tespiti veya model seçimi için kullanılmaz.

![Anomali eşikleri](graphs/anomaly_thresholds.png)

## 7. Performans sonuçları (10 puan)

450 test kaydı: 300 normal, 150 anomali. Pozitif sınıf anomalidir. Accuracy = (TP+TN)/N; Precision = TP/(TP+FP); Recall = TP/(TP+FN); F1 = 2×Precision×Recall/(Precision+Recall). MSE ve MAE, standardize edilmiş test sensörleri ile yeniden oluşturulan değerler arasındaki hatalardır. Tablodaki süreler yalnızca model.fit zamanını gösterir.

| Metrik | MSE | MAE | Huber |
|---|---:|---:|---:|
| Accuracy | 0.935556 | 0.853333 | 0.933333 |
| Precision | 0.875776 | 0.875000 | 0.894737 |
| Recall | 0.940000 | 0.653333 | 0.906667 |
| F1-Score | 0.906752 | 0.748092 | 0.900662 |
| Test MSE | 1.585893 | 1.636001 | 1.586017 |
| Test MAE | 0.851421 | 0.692643 | 0.830113 |
| Eğitim süresi (s) | 6.328 | 6.055 | 6.664 |
| Anomali eşiği | 1.021355 | 1.024886 | 1.099814 |
| Ortak doğrulama MSE | 0.478557 | 0.538008 | **0.477777** |
| True Negative | 280 | 286 | 284 |
| False Positive | 20 | 14 | 16 |
| False Negative | 9 | 52 | 14 |
| True Positive | 141 | 98 | 136 |

MSE en yüksek test F1 ve Recall değerlerine, Huber en yüksek test Precision değerine ulaştı. MAE, büyük hataları MSE kadar cezalandırmaz; bu deneyde 52 arızayı kaçırmıştır ve test MAE'si daha düşük olmasına karşın anomali sınıflandırma başarısı daha düşüktür. **Huber yalnızca quiz'in doğrulama ortak MSE ölçütüne göre kaydedildi.** MSE ile fark 0.000780 düzeyindedir; bir tohumla yapılan sentetik deney, genel üstünlük iddiasını desteklemez. Test performansını gördükten sonra model seçimi değiştirilmemiştir.

| MSE | MAE | Huber |
|---|---|---|
| ![MSE](graphs/confusion_mse.png) | ![MAE](graphs/confusion_mae.png) | ![Huber](graphs/confusion_huber.png) |

Arıza türü bazında gerçek pozitif sayısı (her tür 30 kayıt):

| Arıza türü | MSE | MAE | Huber |
|---|---:|---:|---:|
| Aşırı sıcaklık | 30/30 | 29/30 | 30/30 |
| Yüksek titreşim | 30/30 | 30/30 | 30/30 |
| Yüksek basınç | 29/30 | 6/30 | 29/30 |
| Yüksek motor devri | 29/30 | 30/30 | 29/30 |
| Aşırı akım | 23/30 | 3/30 | 18/30 |

Kaydedilen Huber modelinin 14 yanlış negatifinin 12'si aşırı akım senaryosundadır. Bu sınırlama önemlidir; gerçek tesis kullanımına geçmeden önce akım sensörünün normal ilişkileri daha gerçekçi şekilde modellenmelidir. Ayrıntı: `reports/fault_detection.csv`.

Tam duyarlıklı metrikler `results.csv`, kayıt bazlı sonuçlar `reports/test_predictions.csv`, kalibrasyon skorları `reports/validation_scores.csv` dosyalarında bulunur.

## 8. Zorunlu sistem doğrulaması (10 puan)

Kaydedilmiş Huber modeliyle eğitim tekrarlanmadan çalıştırılan testler:

| Senaryo | Beklenen | Gerçek | Skor | Durum |
|---|---|---|---:|---|
| Normal çalışma | Normal | Normal | 0.175615 | Başarılı |
| Aşırı sıcaklık (105) | Anomali | Anomali | 6.380300 | Başarılı |
| Yüksek titreşim (4.5) | Anomali | Anomali | 9.160198 | Başarılı |
| Negatif motor devri | Hata | Hata | — | Başarılı |
| Eksik Pressure sensörü | Hata | Hata | — | Başarılı |
| Current alanına metin | Hata | Hata | — | Başarılı |
| Tüm sensörler sıfır | Hata | Hata | — | Başarılı |
| Aynı sensör, farklı bakım/arşiv | Aynı tahmin | İkisi de normal | 0.175615 (her ikisi) | Başarılı |

Eşik her senaryo için 1.099814'tür. Başka makine kimliği, bakım açıklaması ve geçmiş arşiv metni kullanıldığında skor ve tahmin birebir aynı kaldı. Çünkü tahmin API'si yalnızca altı sensörü seçer. Hata mesajları ve tam skorlar `reports/scenario_results.csv` dosyasındadır. Ek testler NaN, sonsuz değer, boolean, eksik model bileşeni, taşma ve geçersiz girdi biçimlerini kapsar.

## 9. Kaydetme ve yeniden yükleme (10 puan)

- `anomaly_model.keras`: gerçek eğitilmiş Huber Autoencoder modeli.
- `scaler.joblib`: yalnızca eğitime fit edilmiş StandardScaler.
- `config.json`: doğru sensör sırası, eşik, kalibrasyon ve eğitim ayarları.
- `predict.py`: eğitim çağırmadan kayıtlı bileşenlerden tahmin yapar.

Model kaydedilmeden önceki ve Keras üzerinden tekrar yüklendikten sonraki 450 test kaydının tüm yeniden oluşturma değerleri, skorları ve sınıfları karşılaştırıldı. Maksimum mutlak yeniden oluşturma farkı = 0.0; maksimum mutlak skor farkı = 0.0; sınıf eşleşmesi = 450/450. Ayrıca 10 tekil API tahmini eşleşti. Scaler ve eşik değişmedi. Kanıt: `reports/reload_check.json` ve `reports/reload_predictions.csv`.

## 10. Teknik değerlendirme — yedi soru (5 puan)

**1. Bottleneck katmanının görevi nedir?** Altı boyutlu girdinin üç boyutlu sıkıştırılmış temsilini öğrenir. Modelin her şeyi doğrudan kopyalaması yerine normal çalışma özelliklerini temsil ederek yeniden üretmesini teşvik eder. Normalden farklı örneklerde yeniden oluşturma hatasının artması beklenir.

**2. MSE, MAE ve Huber Loss arasındaki fark nedir?** MSE, hata karesinin ortalamasıdır ve büyük hatalara daha duyarlıdır. MAE, mutlak hatanın ortalamasıdır ve büyük hatalara doğrusal ceza uygular. Huber, mutlak hata delta'dan küçük/eşit ise 0.5×hata², büyük ise delta×(mutlak hata−0.5×delta) kullanır. Bu deneyde delta=1.0.

**3. Hangi kayıp fonksiyonu daha başarılı oldu?** Quiz model seçimi için Huber; ortak doğrulama MSE 0.477777, MSE modelinde 0.478557, MAE modelinde 0.538008. Test F1 ise MSE 0.906752 ile en yüksektir, Huber 0.900662, MAE 0.748092. Seçim testten bağımsız tutuldu.

**4. Üç modelin toplam iterasyon sayısı kaçtır?** ceil(1050/32)=33 batch/epoch. Son batch 26 kayıt. 33×20=660 güncelleme/model. 660×3=1.980 toplam optimizer güncellemesi. Gerçek Keras optimizer sayacı her modelde 660 olarak doğrulandı.

**5. Hangi sütunlar dışarıda bırakıldı?** Record_ID, Machine_ID, Is_Anomaly, Maintenance_Note ve Archived_Task. Bunlar kimlik, etiket veya metinsel bilgilerdir; sensör girdisi değildir ve etiket sızıntısı veya ilgisiz öğrenmeye yol açabilir. Yalnızca Temperature, Vibration, Pressure, Motor_RPM, Current, Working_Hours kullanılmıştır.

**6. Hangi arşiv gereksinimleri kapsam dışıdır?** A-102 (NLP üç sınıflı duygu analizi), A-104 (personel takip ve UI), A-105 (iki nöron, Softmax, categorical crossentropy ve 100 epoch), A-106 (satış tahmini), A-108 (yemek menüsü). A-101, A-103 ve A-107 bakım bağlamıyla ilgilidir, ancak bunların metinleri de model girdisi değildir.

**7. Eşik yükseltilirse ne olur?** Daha az kayıt anomali sayılır; yanlış pozitifler azalabilir, fakat gerçek anomalilerin kaçırılma olasılığı (false negative) artabilir ve Recall düşebilir. Sabit model skorlarında eşik arttıkça tahmin edilen pozitif sayısı artamaz. Önemli olan maliyet/riske uygun eşiktir; bu quiz'de istenen 95. yüzdelik bozulmaz.

## 11. Proje içeriği ve doğrulama

| Dosya/dizin | Amaç |
|---|---|
| generate_dataset.py, preprocess.py | Üretim, bölme ve ölçeklendirme |
| model.py, train.py, evaluate.py, main.py | Mimari, eğitim, model seçimi, ölçüm |
| predict.py, scenarios.py, examples/ | Bağımsız tahmin, sistem senaryoları ve örnekler |
| factory_dataset.csv | 1.650 kayıt |
| anomaly_model.keras, scaler.joblib, config.json | Tahmin için gerekli üç bileşen |
| results.csv, reports/ | Gerçek metrikler, epoch geçmişi, tahminler, test logları |
| graphs/ | 7 deney grafiği |
| tests/ | Otomatik regresyon testleri |
| requirements.txt, AGENTS.md | Bağımlılıklar ve çalışma kuralları |
| AI_LOG.md | Yapay zekâ desteği, düzenlemeler ve doğrulama geçmişi |

Model, scaler ve config birlikte kullanılmalıdır. `joblib` pickle tabanlıdır; yalnız güvenilir yerel proje dosyaları yüklenmelidir. Gerçek tesis ortamına taşımadan önce saha verileri, arıza çeşitliliği, zaman bazlı bölme, dağılım kayması, güvenlik ve uzman validasyonu gerekir.

**GitHub teslimi:** Paket yerel olarak hazırlandı. Repository oluşturma/yükleme öğrenci onayına bırakılmıştır; Classroom'a repository bağlantısı öğrenci tarafından teslim edilmelidir.

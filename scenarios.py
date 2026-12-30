"""PDF'deki sekiz doğrulama senaryosu. Beklenen ve gerçekleşen ayrı kaydedilir."""
from settings import FEATURES
from predict import InputError

NORMAL = dict(zip(FEATURES, (50, 0.8, 3.5, 1400, 10, 12.5)))
SCENARIOS = [
    ("Normal çalışma", NORMAL, "Normal"),
    ("Aşırı sıcaklık", {**NORMAL, "Temperature": 105}, "Anomali"),
    ("Yüksek titreşim", {**NORMAL, "Vibration": 4.5}, "Anomali"),
    ("Negatif motor devri", {**NORMAL, "Motor_RPM": -50}, "Hata"),
    ("Eksik sensör bilgisi", {k:v for k,v in NORMAL.items() if k != "Pressure"}, "Hata"),
    ("Sayısal alana metin", {**NORMAL, "Current": "on"}, "Hata"),
    ("Tüm sensörler sıfır", dict.fromkeys(FEATURES, 0), "Hata"),
]
META_PAIR = (
    {**NORMAL, "Machine_ID":"M-001", "Maintenance_Note":"Bakım tamamlandı", "Archived_Task":"A-103"},
    {**NORMAL, "Machine_ID":"M-002", "Maintenance_Note":"Kontrol gerekli", "Archived_Task":"A-105: Softmax, 100 epoch"},
)

def run_scenarios(predictor):
    results = []
    for name, record, expected in SCENARIOS:
        try:
            result = predictor.predict(record)
            actual, score, message = result["label"], result["score"], ""
        except InputError as exc:
            actual, score, message = "Hata", None, str(exc)
        results.append({"scenario":name, "expected":expected, "actual":actual,
                        "passed":actual == expected, "score":score,
                        "threshold":predictor.threshold, "detail":message})
    a, b = (predictor.predict(r) for r in META_PAIR)
    same = a == b
    results.append({"scenario":"Aynı sensörler, farklı bakım/arşiv",
                    "expected":"Aynı", "actual":"Aynı" if same else "Farklı",
                    "passed":same, "score":a["score"], "threshold":predictor.threshold,
                    "detail":f"M-001: {a['label']}, skor={a['score']:.12g}; M-002: {b['label']}, skor={b['score']:.12g}"})
    return results

"""Sabit tohumla 1500 normal ve 150 arızalı sentetik kayıt üretir."""
import numpy as np
import pandas as pd
from settings import ROOT, FEATURES, RANGES, ARCHIVES, SEED

# Her arıza senaryosunda yalnızca ilgili sensör normal aralığın dışındadır.
FAULTS = (
    ("Temperature", 85, 110, "Aşırı sıcaklık"),
    ("Vibration", 2.8, 5, "Yüksek titreşim"),
    ("Pressure", 6.5, 9, "Yüksek basınç"),
    ("Motor_RPM", 2200, 2800, "Yüksek motor devri"),
    ("Current", 22, 30, "Aşırı akım"),
)

def generate_dataset(path=ROOT / "factory_dataset.csv"):
    rng = np.random.default_rng(SEED)
    low, high = np.array(RANGES).T
    sensor_values = rng.uniform(low, high, size=(1650, len(FEATURES)))
    rows = pd.DataFrame(sensor_values, columns=FEATURES)
    rows["Is_Anomaly"] = 0
    rows["Maintenance_Note"] = "Rutin kontrol: normal çalışma"
    for i, (sensor, lo, hi, note) in enumerate(FAULTS):
        idx = np.arange(1500 + i * 30, 1530 + i * 30)
        rows.loc[idx, sensor] = rng.uniform(lo, hi, size=30)
        rows.loc[idx, "Is_Anomaly"] = 1
        rows.loc[idx, "Maintenance_Note"] = note
    # Arşiv metinleri etiketlerden bağımsız döndürülür ve hiçbir zaman model girdisi olmaz.
    archives = [f"{key}: {val}" for key, val in ARCHIVES.items()]
    archive_idx = np.tile(np.arange(8), int(np.ceil(len(rows) / 8)))[:len(rows)]
    rng.shuffle(archive_idx)
    rows["Archived_Task"] = [archives[i] for i in archive_idx]
    rows["Machine_ID"] = [f"M-{i:03d}" for i in rng.integers(1, 51, len(rows))]
    rows = rows.sample(frac=1, random_state=SEED).reset_index(drop=True)
    rows["Record_ID"] = [f"R-{i:05d}" for i in range(1, len(rows) + 1)]
    rows = rows[["Record_ID", "Machine_ID", *FEATURES, "Is_Anomaly", "Maintenance_Note", "Archived_Task"]]
    rows.to_csv(path, index=False, float_format="%.6f")
    # Dosyadan okunan gerçek değerleri kullanarak deneyin tekrarını garanti et.
    return pd.read_csv(path)

if __name__ == "__main__":
    df = generate_dataset()
    print(df["Is_Anomaly"].value_counts().sort_index())
    print(df.loc[df.Is_Anomaly.eq(1), "Maintenance_Note"].value_counts())

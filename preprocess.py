"""Normal kayıtları böler; scaler yalnızca eğitim normal kayıtlarına fit edilir."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from settings import ROOT, FEATURES, METADATA, SEED

@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    x_train: np.ndarray
    x_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler

def prepare_data(path=ROOT / "factory_dataset.csv"):
    df = pd.read_csv(path)
    if set(df.columns) != set(FEATURES + METADATA):
        raise ValueError("Veri seti sütunları beklenen şema ile eşleşmiyor.")
    if not df.Record_ID.is_unique or df.Is_Anomaly.value_counts().to_dict() != {0:1500, 1:150}:
        raise ValueError("Kayıt kimliği veya sınıf sayıları hatalı.")
    if not np.isfinite(df[list(FEATURES)].to_numpy(dtype=float)).all():
        raise ValueError("Sensör verileri sonlu sayısal değerler olmalıdır.")
    normal = df[df.Is_Anomaly.eq(0)].sample(frac=1, random_state=SEED)
    anomaly = df[df.Is_Anomaly.eq(1)]
    train, val = normal.iloc[:1050].copy(), normal.iloc[1050:1200].copy()
    test = pd.concat([normal.iloc[1200:], anomaly]).sample(frac=1, random_state=SEED).copy()
    scaler = StandardScaler().fit(train[list(FEATURES)])
    def transform(frame):
        return scaler.transform(frame[list(FEATURES)]).astype(np.float32)
    return Split(train, val, test, transform(train), transform(val), transform(test),
                 test.Is_Anomaly.to_numpy(dtype=int), scaler)

if __name__ == "__main__":
    d = prepare_data()
    for name, x in [("Eğitim", d.x_train), ("Doğrulama", d.x_val), ("Test", d.x_test)]:
        print(f"{name}: X={x.shape}, hedef={x.shape}")

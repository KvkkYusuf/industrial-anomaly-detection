"""Eğitimi tekrar etmeden güvenli ve kontrollü tahmin CLI."""
import argparse
import json
import sys
from collections.abc import Mapping
from numbers import Real
from pathlib import Path

from settings import ROOT, FEATURES
import joblib
import numpy as np
import pandas as pd
from tensorflow import keras
from model import reconstruct, reconstruction_scores

class InputError(ValueError):
    """Geçersiz sensör verisi."""

def validate_sensors(record):
    if not isinstance(record, Mapping):
        raise InputError("Girdi, sensör adları içeren JSON nesnesi olmalıdır.")
    values = []
    for feature in FEATURES:
        if feature not in record or record[feature] is None:
            raise InputError(f"Eksik sensör bilgisi: {feature}")
        value = record[feature]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise InputError(f"{feature}: sayısal değer gerekli.")
        try:
            value = float(value)
        except (OverflowError, ValueError) as exc:
            raise InputError(f"{feature}: sonlu sayısal değer gerekli.") from exc
        if not np.isfinite(value):
            raise InputError(f"{feature}: sonlu sayısal değer gerekli.")
        if value < 0:
            raise InputError(f"{feature}: negatif değer geçersiz.")
        values.append(value)
    if not any(values):
        raise InputError("Tüm sensör değerleri sıfır olamaz.")
    # Aşırı büyük ama sonlu float64 değerlerin float32 modelinde taşmasını engelle.
    if max(values) > float(np.finfo(np.float32).max) / 1024:
        raise InputError("Sensör değerleri sayısal işlem aralığının dışında.")
    return pd.DataFrame([values], columns=list(FEATURES))

class Predictor:
    def __init__(self, model, scaler, threshold):
        self.model = model
        self.scaler = scaler
        self.threshold = float(threshold)
        if not np.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("Geçersiz anomali eşiği.")

    @classmethod
    def load(cls, directory=ROOT):
        directory = Path(directory)
        try:
            config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            if config["features"] != list(FEATURES) or config["score_method"] != "MSE":
                raise ValueError("Model yapılandırması güncel sensör şemasıyla uyuşmuyor.")
            model = keras.models.load_model(directory / "anomaly_model.keras", compile=False, safe_mode=True)
            # Güvenilir proje paketinde kaydedilen scaler; dış kaynak pickle yüklemeyin.
            scaler = joblib.load(directory / "scaler.joblib")
            if list(scaler.feature_names_in_) != list(FEATURES):
                raise ValueError("Scaler sensör sıralaması hatalı.")
            return cls(model, scaler, config["threshold"])
        except (OSError, KeyError, ValueError) as exc:
            raise RuntimeError(f"Model bileşenleri yüklenemedi: {exc}") from exc

    def predict(self, record):
        frame = validate_sensors(record)
        x = self.scaler.transform(frame).astype(np.float32)
        with np.errstate(over="ignore", invalid="ignore"):
            score = float(reconstruction_scores(x, reconstruct(self.model, x))[0])
        if not np.isfinite(score):
            raise InputError("Girdi modelin sonlu hesaplama sınırının dışında.")
        is_anomaly = score > self.threshold
        return {"is_anomaly": is_anomaly, "label": "Anomali" if is_anomaly else "Normal",
                "score": score, "threshold": self.threshold}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--json", help="Sensörleri JSON nesnesi olarak verin.")
    group.add_argument("--file", type=Path, help="JSON dosyası.")
    parser.add_argument("--artifacts", type=Path, default=ROOT, help="Model bileşenlerinin dizini.")
    args = parser.parse_args()
    try:
        record = json.loads(args.json if args.json is not None else args.file.read_text(encoding="utf-8"))
        validate_sensors(record)
        result = Predictor.load(args.artifacts).predict(record)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (InputError, RuntimeError, OSError, ValueError) as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())

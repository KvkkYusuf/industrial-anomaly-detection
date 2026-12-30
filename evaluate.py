"""Modelden bağımsız ortak MSE skoru ve test performans ölçümleri."""
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from settings import PERCENTILE
from model import reconstruction_scores

def calibrate(x_val, reconstructed):
    scores = reconstruction_scores(x_val, reconstructed)
    return scores, float(np.percentile(scores, PERCENTILE))

def evaluate(x, reconstructed, labels, threshold):
    errors = reconstruction_scores(x, reconstructed)
    pred = (errors > threshold).astype(int)
    matrix = confusion_matrix(labels, pred, labels=[0,1])
    tn, fp, fn, tp = matrix.ravel()
    metrics = {
        "accuracy": accuracy_score(labels, pred),
        "precision": precision_score(labels, pred, zero_division=0),
        "recall": recall_score(labels, pred, zero_division=0),
        "f1": f1_score(labels, pred, zero_division=0),
        "test_mse": float(errors.mean()),
        "test_mae": float(np.abs(x.astype(np.float64) - reconstructed.astype(np.float64)).mean()),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    return metrics, errors, pred, matrix

import json
import numpy as np
import pandas as pd
from settings import ROOT
from preprocess import prepare_data
from predict import Predictor
from model import reconstruct,reconstruction_scores

def test_saved_predictions_match_real_reload():
    report=json.loads((ROOT/"reports/reload_check.json").read_text())
    assert report["test_samples"]==450
    assert report["all_labels_match"] and report["scaler_values_identical"] and report["threshold_identical"]
    assert not report["training_repeated"]
    rows=pd.read_csv(ROOT/"reports/reload_predictions.csv")
    assert len(rows)==450
    np.testing.assert_array_equal(rows.before_label,rows.after_label)
    np.testing.assert_allclose(rows.before_score,rows.after_score,rtol=1e-6,atol=1e-7)
    data=prepare_data()
    loaded=Predictor.load()
    scores=reconstruction_scores(data.x_test,reconstruct(loaded.model,data.x_test))
    np.testing.assert_allclose(rows.after_score,scores,rtol=1e-6,atol=1e-7)
    np.testing.assert_array_equal(rows.after_label,(scores>loaded.threshold).astype(int))

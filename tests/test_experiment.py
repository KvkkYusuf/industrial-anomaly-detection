import json
import numpy as np
import pandas as pd
from settings import ROOT, LOSS_NAMES
from model import build_model, parameter_count
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

def test_model_architecture():
    model=build_model()
    assert model.input_shape==(None,6) and model.output_shape==(None,6)
    assert [l.units for l in model.layers]==[64,32,16,3,16,32,64,6]
    assert [l.activation.__name__ for l in model.layers]==["relu"]*7+["linear"]
    assert model.count_params()==parameter_count()==6217

def test_equal_weights_and_iterations():
    results=pd.read_csv(ROOT/"results.csv")
    assert tuple(results.model)==LOSS_NAMES
    assert results.initial_weights_sha256.nunique()==1
    assert results.iterations.tolist()==[660,660,660]
    assert results.iterations.sum()==1980
    assert (results.training_seconds>0).all()
    assert np.isfinite(results[["final_train_loss","final_val_loss","validation_common_mse"]]).all().all()
    history=pd.read_csv(ROOT/"reports/training_history.csv")
    assert len(history)==60
    for name, block in history.groupby("model"):
        assert block.epoch.tolist()==list(range(1,21))
        row=results.set_index("model").loc[name]
        assert np.isclose(block.loss.iloc[-1], row.final_train_loss)
        assert np.isclose(block.val_loss.iloc[-1], row.final_val_loss)

def test_thresholds_selection_and_metrics():
    results=pd.read_csv(ROOT/"results.csv").set_index("model")
    scores=pd.read_csv(ROOT/"reports/validation_scores.csv")
    preds=pd.read_csv(ROOT/"reports/test_predictions.csv")
    config=json.loads((ROOT/"config.json").read_text())
    assert len(scores)==150
    assert config["selected_model"]==results.validation_common_mse.idxmin()
    assert np.isclose(config["threshold"],results.loc[config["selected_model"],"threshold"])
    for name in LOSS_NAMES:
        row=results.loc[name]
        assert np.isclose(row.threshold,np.percentile(scores[name],95))
        assert np.isclose(row.validation_common_mse,scores[name].mean())
        block=preds[preds.model==name]
        assert len(block)==450
        np.testing.assert_array_equal(block.predicted,(block.score>row.threshold).astype(int))
        assert np.isclose(row.test_mse,block.score.mean())
        assert confusion_matrix(block.actual,block.predicted,labels=[0,1]).ravel().tolist()==[row.tn,row.fp,row.fn,row.tp]
        for key,fn in [("accuracy",accuracy_score),("precision",precision_score),("recall",recall_score),("f1",f1_score)]:
            assert np.isclose(row[key],fn(block.actual,block.predicted))

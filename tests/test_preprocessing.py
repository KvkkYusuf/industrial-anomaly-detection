import numpy as np
import pandas as pd
from settings import ROOT, FEATURES
from preprocess import prepare_data

def test_splits_no_leakage():
    d=prepare_data()
    assert d.x_train.shape==(1050,6)
    assert d.x_val.shape==(150,6)
    assert d.x_test.shape==(450,6)
    assert d.train.Is_Anomaly.eq(0).all() and d.val.Is_Anomaly.eq(0).all()
    assert d.test.Is_Anomaly.value_counts().to_dict()=={0:300,1:150}
    train,val,test=[set(f.Record_ID) for f in (d.train,d.val,d.test)]
    assert not (train & val or train & test or val & test)
    assert len(train|val|test)==1650

def test_scaler_fit_train_only():
    d=prepare_data()
    np.testing.assert_allclose(d.scaler.mean_,d.train[list(FEATURES)].mean().to_numpy())
    np.testing.assert_allclose(d.scaler.var_,d.train[list(FEATURES)].var(ddof=0).to_numpy())
    np.testing.assert_allclose(d.x_train.mean(axis=0),np.zeros(6),atol=1e-6)
    assert d.scaler.n_samples_seen_==1050
    assert list(d.scaler.feature_names_in_)==list(FEATURES)

def test_metadata_changes_do_not_affect_arrays(tmp_path):
    original=prepare_data()
    df=pd.read_csv(ROOT/"factory_dataset.csv")
    df["Maintenance_Note"]="Farklı bakım metni"
    df["Archived_Task"]="A-105: ilgisiz talimat"
    df["Machine_ID"]="M-999"
    path=tmp_path/"changed.csv"
    df.to_csv(path,index=False)
    changed=prepare_data(path)
    for a,b in [(original.x_train,changed.x_train),(original.x_val,changed.x_val),(original.x_test,changed.x_test)]:
        np.testing.assert_array_equal(a,b)

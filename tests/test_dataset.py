import pandas as pd
import numpy as np
from settings import ROOT, FEATURES, RANGES, ARCHIVES
from generate_dataset import generate_dataset, FAULTS

def test_dataset_counts_schema_ranges():
    df = pd.read_csv(ROOT/"factory_dataset.csv")
    assert df.shape == (1650,11)
    assert df.Record_ID.is_unique
    assert df.Is_Anomaly.value_counts().to_dict() == {0:1500,1:150}
    normal = df[df.Is_Anomaly==0]
    for f, (low, high) in zip(FEATURES,RANGES):
        assert normal[f].between(low,high).all()
    assert df.notna().all().all()

def test_five_scenarios_and_single_fault_sensor():
    df=pd.read_csv(ROOT/"factory_dataset.csv")
    anomalies=df[df.Is_Anomaly==1]
    assert anomalies.Maintenance_Note.nunique()==5
    for sensor,lo,hi,note in FAULTS:
        rows=anomalies[anomalies.Maintenance_Note==note]
        assert len(rows)==30 and rows[sensor].between(lo,hi).all()
        for f,(a,b) in zip(FEATURES,RANGES):
            if f!=sensor:
                assert rows[f].between(a,b).all()

def test_all_archive_records():
    df=pd.read_csv(ROOT/"factory_dataset.csv")
    for key, text in ARCHIVES.items():
        assert df.Archived_Task.eq(f"{key}: {text}").any()

def test_reproducible_data(tmp_path):
    generated=tmp_path/"new.csv"
    generate_dataset(generated)
    assert generated.read_bytes()==(ROOT/"factory_dataset.csv").read_bytes()

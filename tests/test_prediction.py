import json
import subprocess
import sys
import numpy as np
import pytest
from settings import ROOT, FEATURES
from predict import Predictor, InputError, validate_sensors
from scenarios import NORMAL, SCENARIOS, META_PAIR, run_scenarios

@pytest.fixture(scope="module")
def predictor():
    return Predictor.load()

@pytest.mark.parametrize("name,record,expected", SCENARIOS)
def test_quiz_scenarios(predictor,name,record,expected):
    if expected=="Hata":
        with pytest.raises(InputError):
            predictor.predict(record)
    else:
        assert predictor.predict(record)["label"]==expected

def test_same_sensor_different_metadata(predictor):
    assert predictor.predict(META_PAIR[0])==predictor.predict(META_PAIR[1])

@pytest.mark.parametrize("value", [float("nan"),float("inf"),float("-inf"),True,"50",None,10**400,1e100])
def test_invalid_values(value):
    with pytest.raises(InputError):
        validate_sensors({**NORMAL,"Temperature":value})

@pytest.mark.parametrize("record", [[], {}, [1,2,3,4,5,6], "text"])
def test_invalid_shape(record):
    with pytest.raises(InputError):
        validate_sensors(record)

def test_missing_files(tmp_path):
    with pytest.raises(RuntimeError,match="yüklenemedi"):
        Predictor.load(tmp_path)

def test_cli_without_training(predictor):
    command=[sys.executable,str(ROOT/"predict.py"),"--json",json.dumps(NORMAL)]
    proc=subprocess.run(command,capture_output=True,text=True,timeout=60,cwd=ROOT)
    assert proc.returncode==0,proc.stderr
    response=json.loads(proc.stdout)
    assert response["label"]==predictor.predict(NORMAL)["label"]
    assert np.isclose(response["score"],predictor.predict(NORMAL)["score"])
    invalid=subprocess.run([sys.executable,str(ROOT/"predict.py"),"--json",'{"Temperature":"text"}'],
                           capture_output=True,text=True,timeout=60,cwd=ROOT)
    assert invalid.returncode==2 and "Hata:" in invalid.stderr and "Traceback" not in invalid.stderr

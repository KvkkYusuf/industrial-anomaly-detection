"""Üç modelin kontrollü, gerçek Keras deneyini yürütür."""
from settings import (ROOT, FEATURES, SEED, EPOCHS, BATCH_SIZE, LEARNING_RATE, HUBER_DELTA,
                      PERCENTILE, LOSS_NAMES)
import hashlib
import json
import math
import platform
import time
from importlib.metadata import version
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from model import build_model, compile_model, parameter_count, reconstruct
from generate_dataset import generate_dataset
from preprocess import prepare_data
from evaluate import calibrate, evaluate
from predict import Predictor
from scenarios import run_scenarios
from plots import draw_plots

def digest(weights):
    h = hashlib.sha256()
    for w in weights:
        h.update(w.tobytes())
    return h.hexdigest()

def ds(x):
    # Veri bölme zaten sabit tohumla karıştırıldı. Tüm modeller aynı batch sırasını görür.
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    options.experimental_deterministic = True
    return tf.data.Dataset.from_tensor_slices((x,x)).batch(BATCH_SIZE, drop_remainder=False).with_options(options)

def train_all():
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    generate_dataset()
    data = prepare_data()
    for name, frame, x in (("train",data.train,data.x_train),
                           ("validation",data.val,data.x_val), ("test",data.test,data.x_test)):
        print(f"{name}: X={x.shape}, target={x.shape}, normal={(frame.Is_Anomaly==0).sum()}, anomaly={(frame.Is_Anomaly==1).sum()}", flush=True)
    pd.concat([data.train.assign(split="train"),data.val.assign(split="validation"),
               data.test.assign(split="test")])[["Record_ID","Is_Anomaly","split"]].to_csv(reports/"split_manifest.csv",index=False)
    base = build_model()
    initial = [w.copy() for w in base.get_weights()]
    expected_hash = digest(initial)
    assert base.count_params() == parameter_count() == 6217
    summary = []
    base.summary(print_fn=lambda line: summary.append(line))
    (reports/"model_summary.txt").write_text("\n".join(summary)+"\n",encoding="utf-8")
    print("\n".join(summary), flush=True)
    models, rows, histories, val_scores, test_scores, matrices, predictions = {}, [], [], {}, {}, {}, []
    for name in LOSS_NAMES:
        keras.utils.set_random_seed(SEED)
        model = compile_model(build_model(), name)
        model.set_weights(initial)
        start_hash = digest(model.get_weights())
        assert start_hash == expected_hash and int(model.optimizer.iterations.numpy()) == 0
        start = time.perf_counter()
        history = model.fit(ds(data.x_train), validation_data=ds(data.x_val),
                            epochs=EPOCHS, verbose=2, shuffle=False)
        elapsed = time.perf_counter() - start
        iterations = int(model.optimizer.iterations.numpy())
        assert iterations == EPOCHS*math.ceil(len(data.x_train)/BATCH_SIZE)
        scores, threshold = calibrate(data.x_val, reconstruct(model,data.x_val))
        assert np.isfinite(scores).all()
        val_scores[name] = scores
        models[name] = model
        rows.append({"model":name,"validation_common_mse":float(scores.mean()),
                     "threshold":threshold,"training_seconds":elapsed,
                     "final_train_loss":history.history["loss"][-1],
                     "final_val_loss":history.history["val_loss"][-1],
                     "iterations":iterations,"initial_weights_sha256":start_hash})
        for i,(loss,val_loss) in enumerate(zip(history.history["loss"],history.history["val_loss"]),1):
            histories.append({"model":name,"epoch":i,"loss":loss,"val_loss":val_loss})
        print(f"{name}: ortak val MSE={scores.mean():.9f}, threshold={threshold:.9f}, iterations={iterations}, time={elapsed:.2f}s",flush=True)
    # Test verisi henüz hiçbir model/threshold seçiminde kullanılmamıştır.
    winner = min(rows,key=lambda row:row["validation_common_mse"])
    name = winner["model"]
    model = models[name]
    print(f"Seçilen model: {name} (yalnızca doğrulama ortak MSE)",flush=True)
    # İlk test tahminleri, seçim tamamlandıktan sonra hesaplanır.
    for row in rows:
        n = row["model"]
        metrics, scores, pred, matrix = evaluate(data.x_test,reconstruct(models[n],data.x_test),
                                                 data.y_test,row["threshold"])
        row.update(metrics)
        test_scores[n], matrices[n] = scores, matrix
        predictions.extend({"model":n,"Record_ID":rid,"actual":int(y),"predicted":int(p),
                            "score":score,"threshold":row["threshold"]}
                           for rid,y,p,score in zip(data.test.Record_ID,data.y_test,pred,scores))
    config = {"selected_model":name,"selection_rule":"minimum mean validation reconstruction MSE",
              "features":list(FEATURES),"score_method":"MSE","score_space":"standardized sensors",
              "threshold":winner["threshold"],"threshold_percentile":PERCENTILE,
              "decision":"score > threshold","seed":SEED,"epochs":EPOCHS,
              "batch_size":BATCH_SIZE,"learning_rate":LEARNING_RATE,"huber_delta":HUBER_DELTA}
    (ROOT/"config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    before = Predictor(model, data.scaler, winner["threshold"])
    records = data.test[list(FEATURES)].to_dict("records")
    # Batch skor karşılaştırmasına ek olarak canlı API tahmin örneklerini sakla.
    prior_api = [before.predict(r) for r in records[:10]]
    prior_reconstruction = reconstruct(model,data.x_test)
    model.save(ROOT/"anomaly_model.keras")
    joblib.dump(data.scaler, ROOT/"scaler.joblib")
    after = Predictor.load(ROOT)
    reloaded_x = after.scaler.transform(data.test[list(FEATURES)]).astype(np.float32)
    np.testing.assert_array_equal(data.x_test,reloaded_x)
    new_reconstruction = reconstruct(after.model,reloaded_x)
    np.testing.assert_allclose(prior_reconstruction,new_reconstruction,rtol=1e-6,atol=1e-7)
    _, old_scores, old_pred, _ = evaluate(data.x_test, prior_reconstruction,data.y_test,before.threshold)
    _, new_scores, new_pred, _ = evaluate(reloaded_x,new_reconstruction,data.y_test,after.threshold)
    np.testing.assert_array_equal(old_pred,new_pred)
    np.testing.assert_allclose(old_scores,new_scores,rtol=1e-6,atol=1e-7)
    after_api = [after.predict(r) for r in records[:10]]
    for a,b in zip(prior_api,after_api):
        assert a["label"] == b["label"] and a["is_anomaly"] == b["is_anomaly"]
        np.testing.assert_allclose(a["score"],b["score"],rtol=1e-6,atol=1e-7)
    reload_report={"model":name,"test_samples":len(records),"all_labels_match":bool(np.array_equal(old_pred,new_pred)),
                   "max_abs_reconstruction_diff":float(np.max(np.abs(prior_reconstruction-new_reconstruction))),
                   "max_abs_score_diff":float(np.max(np.abs(old_scores-new_scores))),
                   "single_predictions_checked":len(prior_api),"scaler_values_identical":True,
                   "threshold_identical":before.threshold==after.threshold,
                   "training_repeated":False}
    (reports/"reload_check.json").write_text(json.dumps(reload_report,indent=2)+"\n")
    pd.DataFrame({"Record_ID":data.test.Record_ID.to_numpy(),"before_score":old_scores,"after_score":new_scores,
                  "before_label":old_pred,"after_label":new_pred}).to_csv(reports/"reload_predictions.csv",index=False)
    scenario_results = run_scenarios(after)
    pd.DataFrame(scenario_results).to_csv(reports/"scenario_results.csv",index=False)
    result_df = pd.DataFrame(rows)
    result_df.to_csv(ROOT/"results.csv",index=False)
    history_df=pd.DataFrame(histories)
    history_df.to_csv(reports/"training_history.csv",index=False)
    pd.DataFrame({"Record_ID":data.val.Record_ID.to_numpy(),**val_scores}).to_csv(reports/"validation_scores.csv",index=False)
    pred_df = pd.DataFrame(predictions)
    pred_df.to_csv(reports/"test_predictions.csv",index=False)
    breakdown = pred_df.merge(data.test[["Record_ID", "Maintenance_Note"]], on="Record_ID")
    breakdown = (breakdown[breakdown.actual.eq(1)].groupby(["model","Maintenance_Note"])
                 .predicted.agg(detected="sum", total="count").reset_index())
    breakdown["recall"] = breakdown.detected / breakdown.total
    breakdown.to_csv(reports/"fault_detection.csv",index=False)
    draw_plots(history_df,result_df,val_scores,test_scores,data.y_test,matrices)
    environment = {"python":platform.python_version(),"platform":platform.system(),
                   "packages":{"tensorflow":tf.__version__, **{p:version(p) for p in ["keras","numpy","pandas","scikit-learn","joblib","matplotlib","pytest"]}}}
    (reports/"environment.json").write_text(json.dumps(environment,indent=2)+"\n")
    print(result_df.drop(columns="initial_weights_sha256").to_string(index=False),flush=True)
    print(pd.DataFrame(scenario_results).to_string(index=False),flush=True)
    print(json.dumps(reload_report,indent=2),flush=True)

if __name__ == "__main__":
    train_all()

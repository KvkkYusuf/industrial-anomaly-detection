"""Quiz mimarisi ve karşılaştırılabilir model kurulumları."""
from settings import FEATURES, LEARNING_RATE, HUBER_DELTA
import tensorflow as tf
from tensorflow import keras

UNITS = (6, 64, 32, 16, 3, 16, 32, 64, 6)

def build_model():
    layers = [keras.Input(shape=(len(FEATURES),), name="sensors")]
    for name, units in (("encoder_64",64),("encoder_32",32),("encoder_16",16),
                        ("bottleneck",3),("decoder_16",16),("decoder_32",32),
                        ("decoder_64",64)):
        layers.append(keras.layers.Dense(units, activation="relu", name=name))
    layers.append(keras.layers.Dense(6, activation="linear", name="reconstruction"))
    return keras.Sequential(layers, name="industrial_autoencoder")

def parameter_count():
    return sum((a + 1) * b for a, b in zip(UNITS, UNITS[1:]))

def make_loss(name):
    return {
        "MSE": keras.losses.MeanSquaredError,
        "MAE": keras.losses.MeanAbsoluteError,
        "Huber": lambda: keras.losses.Huber(delta=HUBER_DELTA),
    }[name]()

def compile_model(model, name):
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                  loss=make_loss(name))
    return model

def reconstruct(model, x):
    # Doğrudan çağrı inference için ek tf.data thread havuzu açmaz.
    return model(x, training=False).numpy()

def reconstruction_scores(x, reconstruction):
    import numpy as np
    return np.mean((x.astype(np.float64) - reconstruction.astype(np.float64)) ** 2, axis=1)

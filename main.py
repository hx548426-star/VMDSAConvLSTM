# -*- codeing = utf-8 -*-

import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling
import tensorflow as tf
from tensorflow.keras import layers, models



# Configuration
DATA_ROOT = "./Inputdata"
VARIABLES = ["var1", "var2", "var3", "var4", "var5", "var6"]

SEQ_LEN = 12
OUTPUT_UNITS = 12
BATCH_SIZE = 24
EPOCHS = 40

LR_MIN, LR_MAX = 1e-5, 1e-3
DROP_MIN, DROP_MAX = 0.1, 0.5

CONVLSTM_FILTERS = [64, 32, 16]
DENSE_UNITS = [128, 64]
KERNEL_SIZE = (3, 3)

MODEL_DIR = "./saved_model"
MODEL_NAME = "test1"
os.makedirs(MODEL_DIR, exist_ok=True)

# Sort timestamps
def get_sorted_times(folder):
    files = [f for f in os.listdir(folder) if f.endswith(".tif")]
    times = sorted([os.path.splitext(f)[0] for f in files])
    return times

time_index = get_sorted_times(os.path.join(DATA_ROOT, VARIABLES[0]))


# Read raster and reproject
def read_and_reproject(path, ref_profile):
    with rasterio.open(path) as src:
        if src.crs == ref_profile["crs"]:
            data = src.read(1)
            transform = src.transform
        else:
            data = np.zeros(
                (ref_profile["height"], ref_profile["width"]),
                dtype=np.float32
            )
            reproject(
                source=rasterio.band(src, 1),
                destination=data,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=ref_profile["transform"],
                dst_crs=ref_profile["crs"],
                resampling=Resampling.bilinear
            )
    return np.nan_to_num(data, nan=0.0)


# Load raster
def load_multivariable_series(root, variables, times):
    # reference raster
    ref_path = os.path.join(root, variables[0], f"{times[0]}.tif")
    with rasterio.open(ref_path) as ref:
        ref_profile = ref.profile

    series = []
    for t in times:
        channels = []
        for var in variables:
            path = os.path.join(root, var, f"{t}.tif")
            arr = read_and_reproject(path, ref_profile)
            channels.append(arr)
        series.append(np.stack(channels, axis=-1))
    return np.array(series, dtype=np.float32), ref_profile

raster_series, ref_profile = load_multivariable_series(
    DATA_ROOT, VARIABLES, time_index
)

T, H, W, C = raster_series.shape


# Target time series
target_df = pd.read_csv(os.path.join(DATA_ROOT, "runoff.csv"))
target_df["time"] = target_df["time"].astype(str)
target_df = target_df.set_index("time").loc[time_index]
y_raw = target_df["value"].values.astype(np.float32)


# Normalization

for c in range(C):
    vmin = raster_series[..., c].min()
    vmax = raster_series[..., c].max()
    raster_series[..., c] = (raster_series[..., c] - vmin) / (vmax - vmin + 1e-8)

y_min, y_max = y_raw.min(), y_raw.max()
y_norm = (y_raw - y_min) / (y_max - y_min + 1e-8)

# Build samples

X, y = [], []
for i in range(T - SEQ_LEN - OUTPUT_UNITS + 1):
    X.append(raster_series[i:i + SEQ_LEN])
    y.append(y_norm[i + SEQ_LEN:i + SEQ_LEN + OUTPUT_UNITS])

X = np.array(X, np.float32)
y = np.array(y, np.float32)

split = int(len(X) * 0.8)
train_ds = tf.data.Dataset.from_tensor_slices(
    (X[:split], y[:split])
).shuffle(256).batch(BATCH_SIZE, drop_remainder=True)

val_ds = tf.data.Dataset.from_tensor_slices(
    (X[split:], y[split:])
).batch(BATCH_SIZE, drop_remainder=True)


# ConvLSTM Model
def build_model(seq_len, h, w, c, dropout, lr):
    inp = layers.Input(shape=(seq_len, h, w, c))
    x = inp
    for i, f in enumerate(CONVLSTM_FILTERS):
        x = layers.ConvLSTM2D(
            f, KERNEL_SIZE,
            padding="same",
            return_sequences=(i < len(CONVLSTM_FILTERS) - 1),
            activation="tanh"
        )(x)
        x = layers.BatchNormalization()(x)

    x = layers.GlobalAveragePooling2D()(x)
    for u in DENSE_UNITS:
        x = layers.Dense(u, activation="relu")(x)
        x = layers.Dropout(dropout)(x)

    out = layers.Dense(OUTPUT_UNITS, activation="linear")(x)
    model = models.Model(inp, out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="mse"
    )
    return model


# Sparrow Search Algorithm
def fitness(pos):
    lr, dr = pos
    m = build_model(SEQ_LEN, H, W, C, dr, lr)
    h = m.fit(train_ds, validation_data=val_ds, epochs=6, verbose=0)
    return min(h.history["val_loss"])

def sparrow_search(n=8, iters=8):
    pop = np.column_stack([
        np.random.uniform(LR_MIN, LR_MAX, n),
        np.random.uniform(DROP_MIN, DROP_MAX, n)
    ])
    scores = np.array([fitness(p) for p in pop])
    best = pop[scores.argmin()]

    for _ in range(iters):
        for i in range(n):
            pop[i] = best + np.random.randn(2) * 0.1
            pop[i, 0] = np.clip(pop[i, 0], LR_MIN, LR_MAX)
            pop[i, 1] = np.clip(pop[i, 1], DROP_MIN, DROP_MAX)
            s = fitness(pop[i])
            if s < scores.min():
                scores[i] = s
                best = pop[i]
    return best

best_lr, best_dropout = sparrow_search()


# Final training
model = build_model(
    SEQ_LEN, H, W, C,
    best_dropout, best_lr
)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True
        )
    ]
)


# Prediction
pred_norm = model.predict(X[split:])
pred = pred_norm * (y_max - y_min) + y_min

print("Prediction:", pred.shape)
print("First prediction sample:", pred[0])

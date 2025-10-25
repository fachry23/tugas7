

import os, time, json, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve
)


os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_DETERMINISTIC_OPS"] = "1"

# pyright: reportMissingImports=false
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

# -----------------------------
# Load & split (70/15/15)
# -----------------------------
df = pd.read_csv("processed_kelulusan.csv")

X = df.drop(columns=["Lulus"]).values.astype("float32")
y = df["Lulus"].values.astype("int32")

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=SEED
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
)

print("Shapes:", X_train.shape, X_val.shape, X_test.shape)

# -----------------------------
# Scaling (fit only on TRAIN)
# -----------------------------
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_val   = sc.transform(X_val)
X_test  = sc.transform(X_test)

# -----------------------------
# Model builder
# -----------------------------
def build_mlp(input_dim: int,
              hidden=[32, 16],
              dropout=0.3,
              l2=0.0,
              optimizer="adam",
              lr=1e-3):
    reg = regularizers.l2(l2) if l2 and l2 > 0 else None
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(hidden[0], activation="relu", kernel_regularizer=reg),
        layers.Dropout(dropout),
        layers.Dense(hidden[1], activation="relu", kernel_regularizer=reg),
        layers.Dense(1, activation="sigmoid")
    ])

    if optimizer == "adam":
        opt = keras.optimizers.Adam(learning_rate=lr)
    elif optimizer == "sgd":
        opt = keras.optimizers.SGD(learning_rate=lr, momentum=0.9, nesterov=True)
    else:
        raise ValueError("optimizer harus 'adam' atau 'sgd'")

    model.compile(optimizer=opt,
                  loss="binary_crossentropy",
                  metrics=["accuracy", keras.metrics.AUC(name="AUC")])
    return model

# -----------------------------
# Training helper (with ES)
# -----------------------------
def train_and_eval(name, opt, lr, dropout=0.3, l2=0.0, epochs=100, batch=32):
    print(f"\n=== EXPERIMENT: {name} | opt={opt}, lr={lr}, dropout={dropout}, l2={l2} ===")
    model = build_mlp(X_train.shape[1], hidden=[32,16], dropout=dropout, l2=l2,
                      optimizer=opt, lr=lr)

    es = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True
    )

    t0 = time.perf_counter()
    hist = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs, batch_size=batch,
        callbacks=[es], verbose=0
    )
    dt = time.perf_counter() - t0

  
    y_proba = model.predict(X_test, verbose=0).ravel()
    y_pred  = (y_proba >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average="macro")
    auc = roc_auc_score(y_test, y_proba)

    print(f"[{name}] time: {dt:.2f}s | Test Acc: {acc:.3f} | F1: {f1:.3f} | AUC: {auc:.3f}")
    print("Confusion Matrix (test):\n", confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred, digits=3))

    
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0,1],[0,1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (Test)")
    plt.legend(); plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()
   

    return {
        "name": name, "time_sec": dt,
        "test_acc": acc, "test_f1": f1, "test_auc": auc,
        "history": hist.history
    }

# -----------------------------
# Run experiments
# -----------------------------
results = []
# Baseline Adam
results.append(train_and_eval(name="MLP-Adam", opt="adam", lr=1e-3, dropout=0.3, l2=0.0))
results.append(train_and_eval(name="MLP-SGDmom", opt="sgd", lr=1e-2, dropout=0.3, l2=0.0))

# -----------------------------
# Ringkasan eksperimen
# -----------------------------
def fmt(r):
    return f"{r['name']}: time={r['time_sec']:.1f}s | Acc={r['test_acc']:.3f} | F1={r['test_f1']:.3f} | AUC={r['test_auc']:.3f}"
print("\n=== SUMMARY ===")
for r in results:
    print(" -", fmt(r))

# -----------------------------
# Learning curve (eksperimen pertama)
# -----------------------------
hist0 = results[0]["history"]
plt.figure(figsize=(6,4))
plt.plot(hist0["loss"], label="Train Loss")
plt.plot(hist0["val_loss"], label="Val Loss")
plt.xlabel("Epoch"); plt.ylabel("Binary Cross-Entropy")
plt.title("Learning Curve — MLP-Adam")
plt.legend(); plt.tight_layout()
plt.show()

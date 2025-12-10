print(">>> Evaluation script started")

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
)
import matplotlib.pyplot as plt

# -----------------------------
# Paths and params
# -----------------------------
DATA_DIR  = "Dataset"
TEST_DIR  = os.path.join(DATA_DIR, "test")

IMG_SIZE   = (224, 224)
BATCH_SIZE = 32

MODEL_PATH = "best_hazard_mobilenet_v2.h5"  # or "hazard_mobilenet_v2.h5"

# -----------------------------
# Data generator for test set
# -----------------------------
print(">>> Building test generator...")

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

test_gen = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False      # IMPORTANT for confusion matrix / mAP
)

# -----------------------------
# Load trained model
# -----------------------------
print(f">>> Loading model from {MODEL_PATH} ...")
model = tf.keras.models.load_model(MODEL_PATH)

# -----------------------------
# Evaluate on test set
# -----------------------------
print(">>> Evaluating on test set...")
test_loss, test_acc = model.evaluate(test_gen)
print(f"\nTest accuracy: {test_acc:.4f}, test loss: {test_loss:.4f}")

# -----------------------------
# Predict on test set
# -----------------------------
print(">>> Predicting on test set...")
test_gen.reset()
y_prob = model.predict(test_gen)              # shape: (N, num_classes)
y_pred = np.argmax(y_prob, axis=1)           # predicted label indices
y_true = test_gen.classes                    # true label indices

# Get class names in correct index order
class_indices = test_gen.class_indices       # {'class_name': index}
idx_to_class = {v: k for k, v in class_indices.items()}
class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

# -----------------------------
# 1) Classification report
# -----------------------------
print(">>> Classification report:")
print(classification_report(y_true, y_pred, target_names=class_names))

# -----------------------------
# 2) Confusion matrix (pretty)
# -----------------------------
print(">>> Confusion matrix...")
cm = confusion_matrix(y_true, y_pred)
print("Raw confusion matrix:\n", cm)

# Normalize per true class (row)
cm_sum = cm.sum(axis=1, keepdims=True)
cm_norm = np.divide(
    cm.astype("float"),
    cm_sum,
    out=np.zeros_like(cm, dtype=float),
    where=cm_sum != 0,
)

fig, ax = plt.subplots(figsize=(7, 6))

im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues")
cbar = fig.colorbar(im, ax=ax)
cbar.ax.set_ylabel("Normalized frequency", rotation=270, labelpad=15)

# Ticks and labels
ax.set(
    xticks=np.arange(len(class_names)),
    yticks=np.arange(len(class_names)),
    xticklabels=class_names,
    yticklabels=class_names,
    ylabel="True label",
    xlabel="Predicted label",
    title="Confusion Matrix (normalized)",
)

plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

# Put count and % in each cell
thresh = cm_norm.max() / 2.0 if cm_norm.size > 0 else 0.0
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        count = cm[i, j]
        perc = cm_norm[i, j] * 100.0
        text_color = "white" if cm_norm[i, j] > thresh else "black"
        ax.text(
            j,
            i,
            f"{count}\n({perc:.1f}%)",
            ha="center",
            va="center",
            color=text_color,
            fontsize=9,
        )

fig.tight_layout()
plt.savefig("confusion_matrix.png", dpi=200)
plt.close()
print("Saved confusion matrix to confusion_matrix.png")

# -----------------------------
# 3) mAP (mean Average Precision)
# -----------------------------
print(">>> Calculating mAP...")

num_classes = y_prob.shape[1]
y_true_onehot = tf.keras.utils.to_categorical(y_true, num_classes=num_classes)

aps = []
for i, cls_name in enumerate(class_names):
    ap = average_precision_score(y_true_onehot[:, i], y_prob[:, i])
    aps.append(ap)
    print(f"AP for class '{cls_name}': {ap:.4f}")

mAP = float(np.mean(aps)) if len(aps) > 0 else 0.0
print(f"\nOverall mAP (mean of class APs): {mAP:.4f}")

print(">>> Evaluation done.")

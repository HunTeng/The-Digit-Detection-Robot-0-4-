print(">>> Script started")

import os
import json
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# -----------------------------
# Paths confusion
# -----------------------------
DATA_DIR  = "Dataset"
TRAIN_DIR = os.path.join(DATA_DIR, "train") 
VAL_DIR   = os.path.join(DATA_DIR, "val")   # change to "valid" if needed
TEST_DIR  = os.path.join(DATA_DIR, "test")

IMG_SIZE   = (224, 224)
BATCH_SIZE = 32
EPOCHS     = 40   # max epochs (EarlyStopping will usually stop earlier)

# -----------------------------
# Data generators
# -----------------------------
print(">>> Building data generators...")

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

val_test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

val_gen = val_test_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

test_gen = val_test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

num_classes = train_gen.num_classes
print("Classes:", train_gen.class_indices)

# Save label mapping (index -> class) for later use on Raspberry Pi
idx_to_class = {v: k for k, v in train_gen.class_indices.items()}
with open("labels.json", "w") as f:
    json.dump(idx_to_class, f, indent=2)

# -----------------------------
# Build MobileNetV2 model
# -----------------------------
print(">>> Building model...")

base_model = MobileNetV2(
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False  # first stage: freeze backbone

x = GlobalAveragePooling2D()(base_model.output)
x = Dropout(0.2)(x)
outputs = Dense(num_classes, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -----------------------------
# Callbacks (EarlyStopping + best model checkpoint)
# -----------------------------
callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=3,              # stop if val_loss doesn't improve for 3 epochs
        restore_best_weights=True
    ),
    ModelCheckpoint(
        "best_hazard_mobilenet_v2.h5",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )
]

# -----------------------------
# -----------------------------
# Train
# -----------------------------
print(">>> Starting training...")
history = model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen,
    callbacks=callbacks
)

# -----------------------------
import json  # make sure this is at the top of your file

# -----------------------------
# Save training history
# -----------------------------
print(">>> Saving training history...")

history_path = "training_history.json"
with open(history_path, "w") as f:
    json.dump(history.history, f, indent=2)

print(f"Saved training history to {history_path}")

# -----------------------------
# Evaluate on test set
# -----------------------------
print(">>> Evaluating on test set...")
test_loss, test_acc = model.evaluate(test_gen)
print(f"\nTest accuracy: {test_acc:.4f}, test loss: {test_loss:.4f}")

# -----------------------------
# Save model
# -----------------------------
model.save("hazard_mobilenet_v2.h5")
print("Saved final model to hazard_mobilenet_v2.h5")
print("Saved best model during training to best_hazard_mobilenet_v2.h5")
print("Saved label mapping to labels.json")
print(">>> Done")
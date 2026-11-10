import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers
from tensorflow.keras.models import Sequential

# ---------------------------------------------------------------
# Expected folder layout (exactly two classes):
#   data/
#     fake/   *.jpg
#     real/   *.jpg
# ---------------------------------------------------------------
data_dir = "./data"

batch_size = 16
img_height = 64
img_width = 128          # keeps the ~2:1 banknote aspect ratio
epochs = 50

train_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir, validation_split=0.2, subset="training", seed=123,
    image_size=(img_height, img_width), batch_size=batch_size,
    label_mode="binary",
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir, validation_split=0.2, subset="validation", seed=123,
    image_size=(img_height, img_width), batch_size=batch_size,
    label_mode="binary",
)

class_names = train_ds.class_names
assert len(class_names) == 2, "Binary model needs exactly 2 class folders"
print("Classes:", class_names)
FAKE_INDEX = class_names.index("fake")  # folder must be named 'fake'

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(500).prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)

# Simple fully-connected network: flatten pixels -> one hidden layer -> sigmoid
model = Sequential([
    layers.Input(shape=(img_height, img_width, 3)),
    layers.Rescaling(1.0 / 255),
    layers.Flatten(),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid"),   # output in [0, 1]
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
model.summary()

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs,
    callbacks=[tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=8, restore_best_weights=True)],
)

model.save("banknote_model.keras")

# ---------------- Plots ----------------
acc, val_acc = history.history["accuracy"], history.history["val_accuracy"]
loss, val_loss = history.history["loss"], history.history["val_loss"]
epochs_range = range(len(acc))

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label="Training Accuracy")
plt.plot(epochs_range, val_acc, label="Validation Accuracy")
plt.legend(loc="lower right")
plt.title("Accuracy")

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label="Training Loss")
plt.plot(epochs_range, val_loss, label="Validation Loss")
plt.legend(loc="upper right")
plt.title("Loss")
plt.show()


# ---------------- Predict a new image ----------------
def fake_certainty(path):
    """Returns the model's certainty (0-100%) that the bill is fake."""
    img = tf.keras.utils.load_img(path, target_size=(img_height, img_width))
    arr = tf.expand_dims(tf.keras.utils.img_to_array(img), 0)
    p_class1 = float(model.predict(arr, verbose=0)[0][0])
    p_fake = p_class1 if FAKE_INDEX == 1 else 1.0 - p_class1
    print(f"{path}: {100 * p_fake:.1f}% certain this bill is FAKE")
    return p_fake

# fake_certainty("./new_bill.jpg")

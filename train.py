import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt

# ----------------------------------------------------
# Load EMNIST Dataset
# ----------------------------------------------------

(train_ds, test_ds), info = tfds.load(
    "emnist/byclass",
    split=["train", "test"],
    as_supervised=True,
    with_info=True
)

NUM_CLASSES = info.features["label"].num_classes

print("="*50)
print("Training Images :", info.splits["train"].num_examples)
print("Testing Images  :", info.splits["test"].num_examples)
print("Number of Classes :", NUM_CLASSES)
print("="*50)

# ----------------------------------------------------
# Preprocessing
# ----------------------------------------------------

def preprocess(image, label):

    image = tf.cast(image, tf.float32)

    image = image / 255.0

    # Correct EMNIST orientation
    image = tf.image.rot90(image, k=3)
    image = tf.image.flip_left_right(image)

    return image, label

# ----------------------------------------------------
# Data Augmentation
# ----------------------------------------------------

data_augmentation = tf.keras.Sequential([

    tf.keras.layers.RandomRotation(0.08),

    tf.keras.layers.RandomZoom(0.08),

    tf.keras.layers.RandomTranslation(
        0.08,
        0.08
    )

])

BATCH_SIZE = 128

train_ds = (
    train_ds
    .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .shuffle(10000)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

test_ds = (
    test_ds
    .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

# ----------------------------------------------------
# CNN Model
# ----------------------------------------------------

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(28,28,1)),

    data_augmentation,

    tf.keras.layers.Conv2D(
        32,
        (3,3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.Conv2D(
        32,
        (3,3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Dropout(0.25),

    tf.keras.layers.Conv2D(
        64,
        (3,3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.Conv2D(
        64,
        (3,3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Dropout(0.30),

    tf.keras.layers.Conv2D(
        128,
        (3,3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.Conv2D(
        128,
        (3,3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Dropout(0.40),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        512,
        activation="relu"
    ),

    tf.keras.layers.Dropout(0.50),

    tf.keras.layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )

])

# ----------------------------------------------------
# Compile Model
# ----------------------------------------------------

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

model.summary()

# ----------------------------------------------------
# Callbacks
# ----------------------------------------------------

early_stop = tf.keras.callbacks.EarlyStopping(

    monitor="val_accuracy",

    patience=5,

    restore_best_weights=True,

    verbose=1

)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=2,

    min_lr=1e-6,

    verbose=1

)

checkpoint = tf.keras.callbacks.ModelCheckpoint(

    "best_emnist_model.keras",

    monitor="val_accuracy",

    save_best_only=True,

    verbose=1

)

# ----------------------------------------------------
# Train Model
# ----------------------------------------------------

history = model.fit(

    train_ds,

    validation_data=test_ds,

    epochs=30,

    callbacks=[
        early_stop,
        reduce_lr,
        checkpoint
    ],

    verbose=1

)

# ----------------------------------------------------
# Evaluate
# ----------------------------------------------------

loss, accuracy = model.evaluate(test_ds)

print("\n")
print("="*50)
print("Final Accuracy : {:.2f}%".format(accuracy*100))
print("="*50)

# ----------------------------------------------------
# Save Final Model
# ----------------------------------------------------

model.save("emnist_cnn_model.keras")

print("\nModel Saved Successfully!")

# ----------------------------------------------------
# Plot Accuracy
# ----------------------------------------------------

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)

plt.plot(history.history["accuracy"])

plt.plot(history.history["val_accuracy"])

plt.title("Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend(["Training","Validation"])

plt.subplot(1,2,2)

plt.plot(history.history["loss"])

plt.plot(history.history["val_loss"])

plt.title("Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend(["Training","Validation"])

plt.tight_layout()

plt.show()
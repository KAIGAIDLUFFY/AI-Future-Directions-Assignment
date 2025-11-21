"""
train_tf_model.py  (CIFAR-10 version, Keras 3 compatible)

- Loads the CIFAR-10 dataset from tf.keras.datasets.
- Trains a small CNN image classifier using TensorFlow/Keras.
- Evaluates accuracy on the test set.
- Saves the trained model in the .keras format.
- Saves class names to class_names.txt.

Run this FIRST, BEFORE running convert_and_test_tflite.py.
"""

import os
import numpy as np
import tensorflow as tf

# -----------------------------
# Configuration
# -----------------------------
IMG_HEIGHT = 32
IMG_WIDTH = 32
BATCH_SIZE = 64
EPOCHS = 10

OUTPUT_DIR = "tf_model_output"
# IMPORTANT: use a .keras extension for Keras 3
KERAS_MODEL_PATH = os.path.join(OUTPUT_DIR, "cifar10_cnn.keras")


def load_cifar10_dataset():
    """
    Loads CIFAR-10 dataset from tf.keras.datasets.

    CIFAR-10 has 10 classes:
    0: airplane
    1: automobile
    2: bird
    3: cat
    4: deer
    5: dog
    6: frog
    7: horse
    8: ship
    9: truck
    """
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

    print("Train images:", x_train.shape, "Train labels:", y_train.shape)
    print("Test images:", x_test.shape, "Test labels:", y_test.shape)

    class_names = [
        "airplane",
        "automobile",
        "bird",
        "cat",
        "deer",
        "dog",
        "frog",
        "horse",
        "ship",
        "truck",
    ]
    print("Classes:", class_names)

    return (x_train, y_train), (x_test, y_test), class_names


def make_datasets(x_train, y_train, x_test, y_test):
    """
    Builds tf.data.Dataset pipelines with normalization and prefetching.
    """
    def preprocess(image, label):
        image = tf.cast(image, tf.float32) / 255.0  # normalize to [0,1]
        return image, label

    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(buffer_size=50000)
        .map(preprocess, num_parallel_calls=AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(AUTOTUNE)
    )

    test_ds = (
        tf.data.Dataset.from_tensor_slices((x_test, y_test))
        .map(preprocess, num_parallel_calls=AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(AUTOTUNE)
    )

    return train_ds, test_ds


def build_model(num_classes):
    """
    Builds a small CNN for CIFAR-10 image classification.
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(
            32, 3, activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)
        ),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(64, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(128, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(num_classes, activation='softmax'),
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def save_class_names(class_names, output_dir):
    """
    Saves class names to class_names.txt (one per line).
    """
    path = os.path.join(output_dir, "class_names.txt")
    with open(path, "w") as f:
        for name in class_names:
            f.write(name + "\n")
    print(f"Saved class names to {path}")
    return path


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Load CIFAR-10
    (x_train, y_train), (x_test, y_test), class_names = load_cifar10_dataset()

    # 2. Build datasets
    train_ds, test_ds = make_datasets(x_train, y_train, x_test, y_test)

    # 3. Build and train TensorFlow model
    model = build_model(num_classes=len(class_names))
    model.summary()

    history = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=EPOCHS
    )

    # 4. Evaluate on test set
    test_loss, test_acc = model.evaluate(test_ds)
    print(f"Keras model test loss: {test_loss:.4f}")
    print(f"Keras model test accuracy: {test_acc:.4f}")

    # 5. Save Keras model (Keras 3 format, requires .keras extension)
    model.save(KERAS_MODEL_PATH)
    print(f"Saved Keras model to {KERAS_MODEL_PATH}")

    # 6. Save class names
    save_class_names(class_names, OUTPUT_DIR)


if __name__ == "__main__":
    main()
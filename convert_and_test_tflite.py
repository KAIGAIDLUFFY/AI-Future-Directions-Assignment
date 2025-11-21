"""
convert_and_test_tflite.py  (CIFAR-10 version, Keras 3 compatible)

- Loads the TensorFlow/Keras model saved by train_tf_model.py (.keras file).
- Converts it to TensorFlow Lite (.tflite) with basic optimization.
- Evaluates the TFLite model on a sample of the CIFAR-10 test set.
- Prints:
    - Reference Keras accuracy on test set
    - TFLite subset accuracy
    - TFLite model size

Run this AFTER train_tf_model.py.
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

OUTPUT_DIR = "tf_model_output"
# Must match the path in train_tf_model.py
KERAS_MODEL_PATH = os.path.join(OUTPUT_DIR, "cifar10_cnn.keras")
TFLITE_MODEL_PATH = os.path.join(OUTPUT_DIR, "model.tflite")


def load_cifar10_dataset():
    """
    Same CIFAR-10 loader as in train_tf_model.py.
    """
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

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
    print("Test images:", x_test.shape, "Test labels:", y_test.shape)

    return (x_train, y_train), (x_test, y_test), class_names


def make_datasets(x_train, y_train, x_test, y_test):
    """
    Builds tf.data.Dataset pipelines with normalization and prefetching.
    Matches train_tf_model.py.
    """
    def preprocess(image, label):
        image = tf.cast(image, tf.float32) / 255.0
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


def convert_to_tflite(model, output_path):
    """
    Converts a Keras model to TFLite with basic optimization.
    """
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]  # dynamic range quantization
    tflite_model = converter.convert()

    with open(output_path, "wb") as f:
        f.write(tflite_model)

    size_kb = os.path.getsize(output_path) / 1024.0
    print(f"Saved TFLite model to {output_path} ({size_kb:.1f} KB)")
    return output_path


def evaluate_tflite_model(tflite_model_path, dataset, num_batches=20):
    """
    Evaluates the TFLite model on a subset of the dataset (test_ds).
    Assumes dataset yields (normalized_images, labels).
    """
    interpreter = tf.lite.Interpreter(model_path=tflite_model_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    def tflite_predict(batch_images_np):
        # Resize input tensor to batch size
        interpreter.resize_tensor_input(input_details[0]['index'], batch_images_np.shape)
        interpreter.allocate_tensors()
        interpreter.set_tensor(input_details[0]['index'], batch_images_np.astype(np.float32))
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]['index'])
        return output

    total = 0
    correct = 0

    for i, (images, labels) in enumerate(dataset.take(num_batches)):
        images_np = images.numpy()  # already normalized to [0,1]
        preds = tflite_predict(images_np)
        pred_labels = np.argmax(preds, axis=1)

        # labels shape is (batch, 1); flatten for comparison
        labels_np = labels.numpy().reshape(-1)
        correct += np.sum(pred_labels == labels_np)
        total += labels_np.shape[0]

    acc = correct / total if total > 0 else 0.0
    print(f"TFLite subset accuracy over {total} samples: {acc:.4f}")
    return acc


def main():
    # 0. Check that the Keras model file exists
    if not os.path.isfile(KERAS_MODEL_PATH):
        raise FileNotFoundError(
            f"Keras model file not found at {KERAS_MODEL_PATH}. "
            "Run train_tf_model.py first."
        )

    # 1. Load CIFAR-10
    (x_train, y_train), (x_test, y_test), class_names = load_cifar10_dataset()

    # 2. Make datasets
    train_ds, test_ds = make_datasets(x_train, y_train, x_test, y_test)

    # 3. Load the saved Keras model
    print(f"Loading Keras model from {KERAS_MODEL_PATH}")
    model = tf.keras.models.load_model(KERAS_MODEL_PATH)

    # 4. Evaluate Keras model on test set (reference)
    test_loss, test_acc = model.evaluate(test_ds)
    print(f"[Reference] Keras model test accuracy: {test_acc:.4f}")

    # 5. Convert to TensorFlow Lite
    convert_to_tflite(model, TFLITE_MODEL_PATH)

    # 6. Evaluate TFLite model on a subset of test data
    evaluate_tflite_model(TFLITE_MODEL_PATH, test_ds, num_batches=20)


if __name__ == "__main__":
    main()
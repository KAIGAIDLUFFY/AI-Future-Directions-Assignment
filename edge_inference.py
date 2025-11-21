import tflite_runtime.interpreter as tflite
import numpy as np
from PIL import Image

MODEL_PATH = "model.tflite"
LABELS_PATH = "class_names.txt"

# Load labels
with open(LABELS_PATH) as f:
    class_names = [l.strip() for l in f]

# Load TFLite model
interpreter = tflite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

_, height, width, _ = input_details[0]['shape']

def preprocess_image(path):
    img = Image.open(path).convert("RGB").resize((width, height))
    x = np.array(img).astype(np.float32) / 255.0  # normalize
    return x[None, ...]  # add batch dimension

def infer(path):
    x = preprocess_image(path)
    interpreter.set_tensor(input_details[0]['index'], x)
    interpreter.invoke()
    preds = interpreter.get_tensor(output_details[0]['index'])[0]
    idx = int(np.argmax(preds))
    confidence = float(preds[idx])
    print(f"Predicted class: {class_names[idx]}, confidence: {confidence:.2f}")

if __name__ == "__main__":
    infer("test_image.png")  # place a test image in the same folder
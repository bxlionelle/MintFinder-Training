"""
=============================================================
  Hybrid Model — Predict a single image
  Classes: cat_whiskers | lemon_basil | mojito_mint | unknown
  Uses: model.tflite + scaler.pkl + label_map.txt

  Pipeline: CLAHE + Otsu -> Hu Moments (7) + Canny (16) = 23 features
            + MobileNetV2 deep features

  Usage: python predict.py path\to\image.jpg
=============================================================
"""

import sys
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf
import joblib
from PIL import Image
import pillow_heif

pillow_heif.register_heif_opener()


def imread_any(image_path):
    """
    Read an image regardless of format, including HEIC/HEIF (iPhone photos).
    OpenCV can't decode HEIC directly, so we route those through Pillow
    (with pillow-heif registered) and convert to an OpenCV-style BGR array.
    """
    path = Path(image_path)
    if path.suffix.lower() in (".heic", ".heif"):
        img_rgb = np.array(Image.open(path).convert("RGB"))
        return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    return cv2.imread(str(path))

# ─── CONFIG ───────────────────────────────────────────────────
TFLITE_PATH    = "output/model.tflite"
SCALER_PATH    = "output/scaler.pkl"
LABEL_MAP_PATH = "output/label_map.txt"
IMG_SIZE       = (224, 224)
FEATURE_SIZE   = 23   # Hu(7) + Canny(16)
# ──────────────────────────────────────────────────────────────


def load_labels(path):
    """
    Load label map from label_map.txt.
    Format:
      0 cat_whiskers
      1 lemon_basil
      2 mojito_mint
      3 unknown
    """
    labels = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            labels[int(parts[0])] = parts[1]
    return labels


# ─── PREPROCESSING (must match train_model.py exactly) ────────

def apply_clahe(gray_uint8):
    """CLAHE contrast enhancement — same as training."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray_uint8)


def apply_otsu(enhanced_uint8):
    """Otsu background removal — same as training."""
    _, binary = cv2.threshold(
        enhanced_uint8, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return binary


def extract_hu_moments(gray_norm):
    """7 Hu Moment features — same as training."""
    img_uint8 = (gray_norm * 255).astype(np.uint8)
    _, binary = cv2.threshold(img_uint8, 127, 255, cv2.THRESH_BINARY)
    moments   = cv2.moments(binary)
    hu        = cv2.HuMoments(moments).flatten()
    hu        = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)
    return hu  # 7


def extract_canny_features(gray_norm):
    """16 Canny edge density features — same as training."""
    img_uint8 = (gray_norm * 255).astype(np.uint8)
    edges     = cv2.Canny(img_uint8, 50, 150)
    grid      = 4
    h, w      = edges.shape
    cell_h    = h // grid
    cell_w    = w // grid
    features  = []
    for i in range(grid):
        for j in range(grid):
            cell = edges[
                i * cell_h:(i + 1) * cell_h,
                j * cell_w:(j + 1) * cell_w
            ]
            features.append(np.sum(cell) / (cell.size + 1e-10))
    return np.array(features)  # 16


def extract_classical_features(image_path, scaler):
    """
    Full classical feature extraction — must match train_model.py:
      Grayscale -> CLAHE -> Otsu -> Normalize
      -> Hu Moments (7) + Canny (16) = 23 features
    """
    img = imread_any(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    img       = cv2.resize(img, IMG_SIZE)
    gray      = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    enhanced  = apply_clahe(gray)
    mask      = apply_otsu(enhanced)
    masked    = cv2.bitwise_and(enhanced, enhanced, mask=mask)
    gray_norm = masked / 255.0

    hu    = extract_hu_moments(gray_norm)      # 7
    canny = extract_canny_features(gray_norm)  # 16

    features = np.concatenate([hu, canny]).astype(np.float32)  # 23
    return scaler.transform([features]).astype(np.float32)     # (1, 23)


def preprocess_image(image_path):
    """
    Load image for MobileNetV2 branch.
    Grayscale -> stack to 3 channels -> normalize.
    Must match train_model.py load_image() exactly.
    """
    img = imread_any(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    img      = cv2.resize(img, IMG_SIZE)
    gray     = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)   # stack to 3ch
    arr      = gray_rgb.astype(np.float32) / 255.0
    return np.expand_dims(arr, axis=0)                   # (1, 224, 224, 3)


def predict(image_path):
    # Load label map
    labels = load_labels(LABEL_MAP_PATH)

    # Load scaler
    scaler = joblib.load(SCALER_PATH)

    # Load TFLite model
    interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
    interpreter.allocate_tensors()

    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Prepare both inputs
    image_data     = preprocess_image(image_path)                   # (1, 224, 224, 3)
    classical_data = extract_classical_features(image_path, scaler) # (1, 23)

    # Set inputs by name (image_input / classical_input)
    for detail in input_details:
        if "image" in detail["name"]:
            interpreter.set_tensor(detail["index"], image_data)
        elif "classical" in detail["name"]:
            interpreter.set_tensor(detail["index"], classical_data)

    # Run inference
    interpreter.invoke()
    scores = interpreter.get_tensor(output_details[0]["index"])[0]

    # "unknown" is a real trained class now - just take the argmax
    top_idx  = int(np.argmax(scores))
    top_conf = float(scores[top_idx])
    predicted_label = labels[top_idx]

    # Print results
    print(f"\n-- Prediction Result ---------------------------------")
    print(f"  Image      : {image_path}")
    print(f"  Prediction : {predicted_label}")
    print(f"  Confidence : {top_conf:.2%}")
    print(f"\n  All scores:")
    for idx, score in enumerate(scores):
        bar    = "█" * int(score * 30)
        marker = " <-- predicted" if idx == top_idx else ""
        print(f"    {labels[idx]:<20} {score:.4f}  {bar}{marker}")
    print()

    return predicted_label, top_conf


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_image.jpg>")
        sys.exit(1)
    predict(sys.argv[1])
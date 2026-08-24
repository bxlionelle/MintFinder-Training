"""
=============================================================
  HYBRID Pipeline Trainer
  MobileNetV2 (deep features) + Hu Moments + Canny
  Preprocessing : CLAHE + Otsu
  Classes       : cat_whiskers | lemon_basil | mojito_mint | unknown
  Unknown       : now a REAL trained class (has its own image folder)
  Output        : model.tflite, label_map.txt, reports & plots
=============================================================

  Architecture:
                    Input Image
                        |
          .-------------+--------------.
          |                            |
    MobileNetV2                Classical Branch
    (deep features)         Hu Moments + Canny
          |                      (23 features)
    GlobalAvgPool            Dense(64, relu)
          |                            |
       Dense(256)                      |
          '-------------+--------------'
                   Concatenate
                        |
                   Dense(128)
                   Dropout(0.5)
                        |
                  Dense(4, softmax)
                        |
                     Output

  Unknown handling (v2):
    "unknown" is now trained the same as the other 3 classes, using
    the images in the UNKNOWN dataset folder. No confidence threshold
    is needed anymore at inference time.

  Dataset folder matching:
    Your folders may be named with spaces/CAPS (e.g. "CAT WHISKERS").
    This script matches them automatically regardless of spacing or
    case, so you do NOT need to rename your folders.

  Fixes vs previous version:
    - RandomRotation layer created OUTSIDE load_image() to fix
      "tf.Variable created inside tf.function" crash
    - "unknown" promoted from threshold-only to a real trained class
=============================================================
"""

import os
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image
import pillow_heif

# Register HEIC/HEIF support with Pillow (needed for iPhone photos)
pillow_heif.register_heif_opener()

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import (
    ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
)
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# ─────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────
# Point this at your Model Training folder. Update the path if you move it.
DATASET_DIR      = r"C:\Users\bxlio\OneDrive\Documents\MF-with final dts\Model Training"
IMG_SIZE         = (224, 224)
BATCH_SIZE       = 16
EPOCHS_FROZEN    = 30
EPOCHS_FINE      = 50
VALIDATION_SPLIT = 0.3
SEED             = 42
FEATURE_SIZE     = 23     # Hu(7) + Canny(16)

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# "unknown" is now a real trained class (4th folder of images)
CLASS_NAMES = sorted(["cat_whiskers", "lemon_basil", "mojito_mint", "unknown"])
NUM_CLASSES = len(CLASS_NAMES)


def normalize_dataset_images(base_dir):
    """
    Walk every image in base_dir and re-save it as clean, baseline RGB JPEG.

    This fixes several real-world problems in mixed datasets that make
    tf.image.decode_jpeg() crash mid-training:
      - .png files (different encoding entirely - decode_jpeg can't read them)
      - CMYK-encoded JPEGs (causes "Unsupported color conversion request")
      - RGBA / palette-mode images
      - HEIC/HEIF (converted via pillow-heif)
      - slightly corrupted/truncated files (skipped with a warning)

    After this runs, every image in the dataset is a real, decode_jpeg-safe
    .jpg file, so the tf.data pipeline (which uses decode_jpeg) won't crash
    partway through training.
    """
    base = Path(base_dir)
    exts = ("*.jpg", "*.jpeg", "*.png", "*.heic", "*.HEIC", "*.heif", "*.HEIF",
            "*.JPG", "*.JPEG", "*.PNG")
    all_files = set()
    for pattern in exts:
        all_files.update(base.rglob(pattern))

    converted, skipped, failed = 0, 0, 0
    for path in sorted(all_files):
        jpg_path = path.with_suffix(".jpg")
        is_already_clean_jpg = (
            path.suffix.lower() in (".jpg", ".jpeg") and jpg_path == path
        )

        try:
            img = Image.open(path)
            # Re-encoding is what actually fixes CMYK / RGBA / palette / HEIC.
            # We do it even for files that already look like .jpg, since a
            # bad CMYK jpeg still has a .jpg extension.
            img = img.convert("RGB")
            img.save(jpg_path, "JPEG", quality=95)
            converted += 1

            # Clean up: if the source had a different extension than the
            # output (.png, .heic, .heif), remove it so the later glob scan
            # doesn't pick up the same photo twice as two separate files.
            if path.suffix.lower() != ".jpg" and path != jpg_path:
                path.unlink()
        except Exception as e:
            failed += 1
            print(f"  WARNING: Could not process {path.name}: {e}")

    print(f"  Normalized {converted} image(s) to clean RGB JPEG "
          f"({failed} failed and were skipped)")
    return converted, failed


def find_class_dir(base_dir, class_name):
    """
    Match a class name like 'cat_whiskers' to an actual folder that may
    be named differently, e.g. 'CAT WHISKERS' or 'Cat_Whiskers'.
    Matching is case-insensitive and ignores spaces/underscores.
    """
    def normalize(s):
        return s.lower().replace(" ", "").replace("_", "").replace("-", "")

    target = normalize(class_name)
    base = Path(base_dir)
    for entry in base.iterdir():
        if entry.is_dir() and normalize(entry.name) == target:
            return entry
    raise RuntimeError(
        f"Could not find a folder matching class '{class_name}' inside "
        f"'{base_dir}'. Found folders: "
        f"{[e.name for e in base.iterdir() if e.is_dir()]}"
    )

# ─────────────────────────────────────────────────────────────
#  CLASSICAL FEATURE EXTRACTION FUNCTIONS
# ─────────────────────────────────────────────────────────────

def apply_clahe(gray_uint8):
    """
    CLAHE - Contrast Limited Adaptive Histogram Equalization.
    Enhances local contrast to reveal vein and edge details.
    Replaces Gabor filter - lightweight and Flutter-friendly.
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray_uint8)


def apply_otsu(enhanced_uint8):
    """
    Otsu Thresholding - automatic background removal.
    Replaces GrabCut - much lighter and Flutter-friendly.
    Returns binary mask (foreground=255, background=0).
    """
    _, binary = cv2.threshold(
        enhanced_uint8, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return binary


def extract_hu_moments(gray_norm):
    """7 Hu Moment features - shape descriptor (rotation/scale invariant)."""
    img_uint8 = (gray_norm * 255).astype(np.uint8)
    _, binary = cv2.threshold(img_uint8, 127, 255, cv2.THRESH_BINARY)
    moments   = cv2.moments(binary)
    hu        = cv2.HuMoments(moments).flatten()
    hu        = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)
    return hu  # 7 features


def extract_canny_features(gray_norm):
    """
    16 Canny edge density features - margin/outline descriptor.
    Divides image into 4x4 grid, records edge density per cell.
    """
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
    return np.array(features)  # 16 features


def extract_classical_features(image_path):
    """
    Full preprocessing + feature extraction:
      Grayscale -> CLAHE -> Otsu -> Normalize
      -> Hu Moments (7) + Canny (16) = 23 features
    """
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"  WARNING: Could not read {image_path}, using zeros.")
        return np.zeros(FEATURE_SIZE, dtype=np.float32)

    img       = cv2.resize(img, IMG_SIZE)
    gray      = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    enhanced  = apply_clahe(gray)
    mask      = apply_otsu(enhanced)
    masked    = cv2.bitwise_and(enhanced, enhanced, mask=mask)
    gray_norm = masked / 255.0

    hu    = extract_hu_moments(gray_norm)      # 7
    canny = extract_canny_features(gray_norm)  # 16

    return np.concatenate([hu, canny]).astype(np.float32)  # 23


# ─────────────────────────────────────────────────────────────
#  STEP 1 - COLLECT ALL IMAGE PATHS & LABELS
# ─────────────────────────────────────────────────────────────
print("\n[1/8] Scanning dataset...")

print("  Normalizing all images to clean RGB JPEG (fixes PNG/HEIC/CMYK "
      "issues that crash training)...")
normalize_dataset_images(DATASET_DIR)

all_paths, all_labels = [], []
for label_idx, class_name in enumerate(CLASS_NAMES):
    class_dir = find_class_dir(DATASET_DIR, class_name)
    images = (list(class_dir.glob("*.jpeg")) +
              list(class_dir.glob("*.jpg"))  +
              list(class_dir.glob("*.png")))
    print(f"    matched '{class_name}' -> {class_dir.name} "
          f"({len(images)} images)")
    for img_path in images:
        all_paths.append(str(img_path))
        all_labels.append(label_idx)

all_paths  = np.array(all_paths)
all_labels = np.array(all_labels)

print(f"  Total images found : {len(all_paths)}")
for idx, name in enumerate(CLASS_NAMES):
    print(f"    [{idx}] {name:<20} {np.sum(all_labels == idx)} images")

if len(all_paths) == 0:
    raise RuntimeError(
        f"No images found in '{DATASET_DIR}'. Check your folder structure."
    )

train_paths, val_paths, train_labels, val_labels = train_test_split(
    all_paths, all_labels,
    test_size=VALIDATION_SPLIT,
    stratify=all_labels,
    random_state=SEED,
)
print(f"  Train : {len(train_paths)} | Val : {len(val_paths)}")

# Save label map (unknown is now class index 3, just like the others)
with open(os.path.join(OUTPUT_DIR, "label_map.txt"), "w") as f:
    for idx, name in enumerate(CLASS_NAMES):
        f.write(f"{idx} {name}\n")
print("  label_map.txt saved.")

# Also as JSON — easier to parse in Dart than the custom .txt format
with open(os.path.join(OUTPUT_DIR, "label_map.json"), "w") as f:
    json.dump({str(idx): name for idx, name in enumerate(CLASS_NAMES)}, f, indent=2)
print("  label_map.json saved.")

# ─────────────────────────────────────────────────────────────
#  STEP 2 - EXTRACT CLASSICAL FEATURES
# ─────────────────────────────────────────────────────────────
print("\n[2/8] Extracting classical features (CLAHE + Otsu + Hu + Canny)...")
print("  Please wait, this may take a few minutes...")

def batch_extract(paths, label=""):
    feats = []
    for i, p in enumerate(paths):
        feats.append(extract_classical_features(p))
        if (i + 1) % 50 == 0:
            print(f"    {label}{i + 1}/{len(paths)} processed...")
    return np.array(feats, dtype=np.float32)

X_train_cl = batch_extract(train_paths, label="Train ")
X_val_cl   = batch_extract(val_paths,   label="Val   ")

scaler     = StandardScaler()
X_train_cl = scaler.fit_transform(X_train_cl)
X_val_cl   = scaler.transform(X_val_cl)
joblib.dump(scaler, os.path.join(OUTPUT_DIR, "scaler.pkl"))

# Also export as JSON — Flutter/Dart has no scikit-learn, so the app applies
# the same (x - mean) / scale transform manually using these two arrays.
scaler_json = {
    "feature_size": FEATURE_SIZE,
    "feature_order": ["hu_0", "hu_1", "hu_2", "hu_3", "hu_4", "hu_5", "hu_6"] +
                      [f"canny_cell_{i}" for i in range(16)],
    "mean": scaler.mean_.tolist(),
    "scale": scaler.scale_.tolist(),
}
with open(os.path.join(OUTPUT_DIR, "scaler.json"), "w") as f:
    json.dump(scaler_json, f, indent=2)
print("  scaler.json saved (for Flutter — apply (x - mean) / scale per feature).")

print(f"  Classical feature shape : {X_train_cl.shape}")
print(f"  Feature size            : {FEATURE_SIZE} (Hu=7, Canny=16)")

# ─────────────────────────────────────────────────────────────
#  STEP 3 - BUILD tf.data PIPELINE
# ─────────────────────────────────────────────────────────────
print("\n[3/8] Building tf.data pipeline...")

# FIX: Create RandomRotation layer OUTSIDE load_image()
# Creating it inside a tf.data map function causes:
# "ValueError: tf.Variable created inside tf.function"
rotation_layer = tf.keras.layers.RandomRotation(factor=0.5, seed=SEED)


def load_image(path, augment=False):
    """
    Load + preprocess image for MobileNetV2 branch.
    Grayscale -> stack 3 channels -> normalize.
    Augmentation: geometric only (no color - grayscale pipeline).
    """
    raw   = tf.io.read_file(path)
    image = tf.image.decode_jpeg(raw, channels=1)      # grayscale
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.image.grayscale_to_rgb(image)            # stack to 3ch
    image = tf.cast(image, tf.float32) / 255.0

    if augment:
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_flip_up_down(image)
        # Random zoom via crop + resize
        crop_size = tf.random.uniform((), 180, 224, dtype=tf.int32)
        image     = tf.image.random_crop(image, [crop_size, crop_size, 3])
        image     = tf.image.resize(image, IMG_SIZE)
        # Random rotation - uses pre-built layer (not created here)
        image     = rotation_layer(tf.expand_dims(image, 0))[0]
        # Slight brightness variation (lighting simulation)
        image     = tf.image.random_brightness(image, 0.15)
        image     = tf.clip_by_value(image, 0.0, 1.0)

    return image


def make_dataset(paths, labels, classical, augment=False, shuffle=False):
    img_ds = tf.data.Dataset.from_tensor_slices(paths).map(
        lambda p: load_image(p, augment),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    cl_ds  = tf.data.Dataset.from_tensor_slices(
        classical.astype(np.float32)
    )
    lbl_ds = tf.data.Dataset.from_tensor_slices(
        tf.one_hot(labels, NUM_CLASSES)
    )
    ds = tf.data.Dataset.zip(((img_ds, cl_ds), lbl_ds))
    if shuffle:
        ds = ds.shuffle(500, seed=SEED)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


train_ds = make_dataset(train_paths, train_labels, X_train_cl,
                        augment=True,  shuffle=True)
val_ds   = make_dataset(val_paths,   val_labels,   X_val_cl,
                        augment=False, shuffle=False)

# ─────────────────────────────────────────────────────────────
#  STEP 4 - BUILD HYBRID MODEL
# ─────────────────────────────────────────────────────────────
print("\n[4/8] Building Hybrid Model...")

base_model = MobileNetV2(
    input_shape=(*IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False   # frozen during phase 1

# Branch A - MobileNetV2 deep features
img_input = tf.keras.Input(shape=(*IMG_SIZE, 3), name="image_input")
x = base_model(img_input, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.BatchNormalization()(x)

# Branch B - Classical features (Hu + Canny = 23)
cl_input = tf.keras.Input(shape=(FEATURE_SIZE,), name="classical_input")
y = layers.Dense(64, activation="relu")(cl_input)
y = layers.BatchNormalization()(y)
y = layers.Dense(64, activation="relu")(y)

# Merge
merged  = layers.Concatenate()([x, y])
merged  = layers.Dense(128, activation="relu")(merged)
merged  = layers.BatchNormalization()(merged)
merged  = layers.Dropout(0.5)(merged)
outputs = layers.Dense(NUM_CLASSES, activation="softmax",
                       name="output")(merged)

model = models.Model(
    inputs=[img_input, cl_input],
    outputs=outputs,
    name="HybridLeafModel"
)
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# ─────────────────────────────────────────────────────────────
#  STEP 5 - PHASE 1: TRAIN HEAD (backbone frozen)
# ─────────────────────────────────────────────────────────────
print("\n[5/8] Phase 1 - Training classification head (backbone frozen)...")

history1 = model.fit(
    train_ds,
    epochs=EPOCHS_FROZEN,
    validation_data=val_ds,
    callbacks=[
        EarlyStopping(monitor="val_loss", patience=10,
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint(os.path.join(OUTPUT_DIR, "best_phase1.keras"),
                        monitor="val_accuracy", save_best_only=True,
                        verbose=1),
    ]
)

# ─────────────────────────────────────────────────────────────
#  STEP 6 - PHASE 2: FINE-TUNE TOP LAYERS
# ─────────────────────────────────────────────────────────────
print("\n[6/8] Phase 2 - Fine-tuning top 30 MobileNetV2 layers...")

base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

history2 = model.fit(
    train_ds,
    epochs=EPOCHS_FINE,
    validation_data=val_ds,
    callbacks=[
        EarlyStopping(monitor="val_loss", patience=10,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=5, min_lr=1e-7, verbose=1),
        ModelCheckpoint(os.path.join(OUTPUT_DIR, "best_phase2.keras"),
                        monitor="val_accuracy", save_best_only=True,
                        verbose=1),
    ]
)

# ─────────────────────────────────────────────────────────────
#  STEP 7 - EVALUATE
# ─────────────────────────────────────────────────────────────
print("\n[7/8] Evaluating model...")

y_true_all, y_pred_all, y_conf_all = [], [], []

for (images, classical), labels in val_ds:
    preds = model.predict([images, classical], verbose=0)
    for pred, label in zip(preds, labels.numpy()):
        y_conf_all.append(float(np.max(pred)))
        y_pred_all.append(int(np.argmax(pred)))
        y_true_all.append(int(np.argmax(label)))

y_true_all = np.array(y_true_all)
y_pred_all = np.array(y_pred_all)
y_conf_all = np.array(y_conf_all)

# Classification report (all 4 classes, including unknown)
report = classification_report(
    y_true_all,
    y_pred_all,
    target_names=CLASS_NAMES,
    zero_division=0
)
print("\n-- Classification Report ----------------------------------")
print(report)
with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
    f.write(report)
print("  classification_report.txt saved.")

# Confidence distribution plot (informational - how confident is the model)
plt.figure(figsize=(8, 4))
plt.hist(y_conf_all, bins=20, color="seagreen", edgecolor="white")
plt.title("Prediction Confidence Distribution")
plt.xlabel("Max Softmax Score")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confidence_distribution.png"), dpi=150)
plt.close()
print("  confidence_distribution.png saved.")

# Confusion matrix (all 4 classes)
cm = confusion_matrix(y_true_all, y_pred_all)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title("Hybrid Model - Confusion Matrix", fontsize=14, fontweight="bold")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
plt.close()
print("  confusion_matrix.png saved.")

# Training curves (merge phase 1 + phase 2)
def merge_hist(h1, h2):
    return {k: h1.history[k] + h2.history[k] for k in h1.history}

hist = merge_hist(history1, history2)
ep   = range(1, len(hist["accuracy"]) + 1)
p1   = len(history1.history["accuracy"])

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(ep, hist["accuracy"],     color="seagreen",  label="Train Acc")
axes[0].plot(ep, hist["val_accuracy"], color="limegreen", label="Val Acc",
             linestyle="--")
axes[0].axvline(p1, color="gray", linestyle=":", label="Fine-tune start")
axes[0].set_title("Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].legend()

axes[1].plot(ep, hist["loss"],     color="crimson", label="Train Loss")
axes[1].plot(ep, hist["val_loss"], color="salmon",  label="Val Loss",
             linestyle="--")
axes[1].axvline(p1, color="gray", linestyle=":", label="Fine-tune start")
axes[1].set_title("Loss")
axes[1].set_xlabel("Epoch")
axes[1].legend()

plt.suptitle("Hybrid MobileNetV2 Training Curves", fontsize=13,
             fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=150)
plt.close()
print("  training_curves.png saved.")

# ─────────────────────────────────────────────────────────────
#  STEP 8 - EXPORT TO TFLITE
# ─────────────────────────────────────────────────────────────
print("\n[8/8] Exporting to TFLite...")

@tf.function(input_signature=[
    tf.TensorSpec(shape=[1, *IMG_SIZE, 3], dtype=tf.float32,
                  name="image_input"),
    tf.TensorSpec(shape=[1, FEATURE_SIZE], dtype=tf.float32,
                  name="classical_input"),
])
def serving_fn(image_input, classical_input):
    return model([image_input, classical_input], training=False)

converter = tf.lite.TFLiteConverter.from_concrete_functions(
    [serving_fn.get_concrete_function()]
)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

tflite_path = os.path.join(OUTPUT_DIR, "model.tflite")
with open(tflite_path, "wb") as f:
    f.write(tflite_model)

size_kb = os.path.getsize(tflite_path) / 1024
print(f"  model.tflite saved  ({size_kb:.1f} KB)")

# ─────────────────────────────────────────────────────────────
#  DONE
# ─────────────────────────────────────────────────────────────
print("\n All done! Files saved to:", OUTPUT_DIR)
print("""
  output/
  ├── model.tflite                  <- deployable hybrid model (~3-4 MB)
  ├── scaler.pkl                    <- classical feature normalizer (Python)
  ├── scaler.json                   <- same normalizer, for Flutter/Dart
  ├── label_map.txt                 <- class index -> class name (4 classes)
  ├── label_map.json                <- same mapping, for Flutter/Dart
  ├── confusion_matrix.png          <- evaluation chart
  ├── confidence_distribution.png   <- informational confidence spread
  ├── training_curves.png           <- accuracy & loss plot
  └── classification_report.txt     <- precision / recall / F1
""")
print(f"  Classes    : {CLASS_NAMES}")
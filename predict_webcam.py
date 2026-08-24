"""
=============================================================
  Live Webcam Predictor — Multithreaded
  Uses: model.tflite + scaler.pkl + label_map.txt

  Pipeline: CLAHE + Otsu -> Hu Moments (7) + Canny (16) = 23 features
            + MobileNetV2 deep features

  Thread Layout:
    Thread 1 (main)      — camera capture + display  (smooth)
    Thread 2 (inference) — CLAHE + Otsu + features + TFLite (heavy)

  Controls:
    Q or ESC  — Quit
    SPACE     — Freeze / Unfreeze frame
    S         — Save current frame + result
=============================================================
"""

import cv2
import numpy as np
import tensorflow as tf
import joblib
import time
import os
import threading
from datetime import datetime

# ─────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────
TFLITE_PATH    = "output/model.tflite"
SCALER_PATH    = "output/scaler.pkl"
LABEL_MAP_PATH = "output/label_map.txt"
IMG_SIZE       = (224, 224)
FEATURE_SIZE   = 23       # Hu(7) + Canny(16)
CAMERA_INDEX   = 0
CAPTURE_W      = 1280
CAPTURE_H      = 720
DISPLAY_W      = 854
DISPLAY_H      = 480
PREDICT_EVERY  = 0.5      # seconds between inference calls
SAVE_DIR       = "webcam_captures"

# ─────────────────────────────────────────────────────────────
#  COLORS (BGR)
# ─────────────────────────────────────────────────────────────
COLOR_BG     = (15,  15,  15)
COLOR_WHITE  = (255, 255, 255)
COLOR_GREEN  = (80,  220, 120)
COLOR_ORANGE = (50,  165, 255)
COLOR_GRAY   = (120, 120, 120)
COLOR_FROZEN = (255, 180, 0)
COLOR_RED    = (60,  60,  220)
CLASS_COLORS = [
    (80,  220, 120),   # cat_whiskers  — green
    (255, 180, 50),    # lemon_basil   — yellow
    (180, 100, 255),   # mojito_mint   — purple
    (120, 120, 120),   # unknown       — gray
]

# ─────────────────────────────────────────────────────────────
#  LOAD RESOURCES
# ─────────────────────────────────────────────────────────────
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


def load_model(path):
    interpreter = tf.lite.Interpreter(model_path=path)
    interpreter.allocate_tensors()
    return interpreter

# ─────────────────────────────────────────────────────────────
#  PREPROCESSING — must match train_model.py exactly
# ─────────────────────────────────────────────────────────────
def apply_clahe(gray_uint8):
    """CLAHE contrast enhancement."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray_uint8)


def apply_otsu(enhanced_uint8):
    """Otsu background removal — returns binary mask."""
    _, binary = cv2.threshold(
        enhanced_uint8, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return binary


def extract_hu_moments(gray_norm):
    """7 Hu Moment features."""
    img_uint8 = (gray_norm * 255).astype(np.uint8)
    _, binary = cv2.threshold(img_uint8, 127, 255, cv2.THRESH_BINARY)
    moments   = cv2.moments(binary)
    hu        = cv2.HuMoments(moments).flatten()
    return -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)  # 7


def extract_canny_features(gray_norm):
    """16 Canny edge density features."""
    img_uint8 = (gray_norm * 255).astype(np.uint8)
    edges     = cv2.Canny(img_uint8, 50, 150)
    grid      = 4
    h, w      = edges.shape
    cell_h    = h // grid
    cell_w    = w // grid
    feats     = []
    for i in range(grid):
        for j in range(grid):
            cell = edges[
                i * cell_h:(i + 1) * cell_h,
                j * cell_w:(j + 1) * cell_w
            ]
            feats.append(np.sum(cell) / (cell.size + 1e-10))
    return np.array(feats)  # 16


def extract_classical_features(img_bgr, scaler):
    """
    Grayscale -> CLAHE -> Otsu -> Normalize
    -> Hu Moments (7) + Canny (16) = 23 features
    """
    gray      = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    enhanced  = apply_clahe(gray)
    mask      = apply_otsu(enhanced)
    masked    = cv2.bitwise_and(enhanced, enhanced, mask=mask)
    gray_norm = masked / 255.0

    feats = np.concatenate([
        extract_hu_moments(gray_norm),      # 7
        extract_canny_features(gray_norm),  # 16
    ]).astype(np.float32)                   # 23

    return scaler.transform([feats]).astype(np.float32)  # (1, 23)

# ─────────────────────────────────────────────────────────────
#  INFERENCE
# ─────────────────────────────────────────────────────────────
def run_inference(interpreter, img_bgr, scaler):
    """
    Run full hybrid inference on a BGR image.
    Returns softmax scores array.
    """
    img_resized = cv2.resize(img_bgr, IMG_SIZE)

    # MobileNetV2 branch — grayscale stacked to 3 channels
    gray        = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    gray_rgb    = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    image_input = (gray_rgb.astype(np.float32) / 255.0)[np.newaxis]  # (1,224,224,3)

    # Classical branch
    classical = extract_classical_features(img_resized, scaler)       # (1, 23)

    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    for detail in input_details:
        if "image" in detail["name"]:
            interpreter.set_tensor(detail["index"], image_input)
        elif "classical" in detail["name"]:
            interpreter.set_tensor(detail["index"], classical)

    interpreter.invoke()
    return interpreter.get_tensor(output_details[0]["index"])[0]

# ─────────────────────────────────────────────────────────────
#  SHARED STATE (thread-safe)
# ─────────────────────────────────────────────────────────────
class SharedState:
    def __init__(self, n_classes):
        self.lock         = threading.Lock()
        self.latest_frame = None
        self.scores       = np.ones(n_classes) / n_classes
        self.pred_time_ms = 0.0
        self.running      = True
        self.frozen       = False
        self.frozen_frame = None

# ─────────────────────────────────────────────────────────────
#  INFERENCE THREAD
# ─────────────────────────────────────────────────────────────
def inference_worker(state, interpreter, scaler):
    """
    Runs continuously in background.
    Grabs latest frame -> runs full pipeline -> updates shared state.
    Never blocks the display thread.
    """
    while state.running:
        with state.lock:
            frame = state.frozen_frame if state.frozen else state.latest_frame

        if frame is None:
            time.sleep(0.05)
            continue

        frame_copy = frame.copy()

        t0 = time.time()
        try:
            scores  = run_inference(interpreter, frame_copy, scaler)
            pred_ms = (time.time() - t0) * 1000

            with state.lock:
                state.scores       = scores
                state.pred_time_ms = pred_ms

        except Exception as e:
            print(f"  [WARN] Inference error: {e}")

        time.sleep(PREDICT_EVERY)

# ─────────────────────────────────────────────────────────────
#  DRAWING HELPERS
# ─────────────────────────────────────────────────────────────
def draw_rounded_rect(img, x1, y1, x2, y2, color, radius=12, alpha=0.7):
    overlay = img.copy()
    cv2.rectangle(overlay, (x1+radius, y1), (x2-radius, y2), color, -1)
    cv2.rectangle(overlay, (x1, y1+radius), (x2, y2-radius), color, -1)
    for cx, cy in [(x1+radius, y1+radius), (x2-radius, y1+radius),
                   (x1+radius, y2-radius), (x2-radius, y2-radius)]:
        cv2.circle(overlay, (cx, cy), radius, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, img)


def draw_bar(img, x, y, w, h, value, color):
    cv2.rectangle(img, (x, y), (x+w, y+h), (40, 40, 40), -1)
    fill = int(w * value)
    if fill > 0:
        cv2.rectangle(img, (x, y), (x+fill, y+h), color, -1)
    cv2.rectangle(img, (x, y), (x+w, y+h), (80, 80, 80), 1)


def put_text(img, text, x, y, scale=0.55, color=COLOR_WHITE, thickness=1):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)

# ─────────────────────────────────────────────────────────────
#  OVERLAY
# ─────────────────────────────────────────────────────────────
def draw_overlay(frame, state, labels, fps):
    with state.lock:
        scores  = state.scores.copy()
        pred_ms = state.pred_time_ms
        frozen  = state.frozen

    h, w     = frame.shape[:2]
    top_idx  = int(np.argmax(scores))
    top_conf = float(scores[top_idx])

    # ── Top banner ────────────────────────────────────────────
    draw_rounded_rect(frame, 10, 10, w-10, 68, COLOR_BG)
    label_text = labels[top_idx].replace("_", " ").title()
    pred_color = CLASS_COLORS[top_idx]

    put_text(frame, label_text, 22, 48,
             scale=1.1, color=pred_color, thickness=2)
    put_text(frame, f"{top_conf:.1%}", w-115, 48,
             scale=1.0, color=pred_color, thickness=2)

    # ── Score bars ────────────────────────────────────────────
    px, py, pw = 10, 84, 270
    bar_gap    = 26
    panel_h    = len(labels) * bar_gap + 20
    draw_rounded_rect(frame, px, py, px+pw, py+panel_h, COLOR_BG)
    for idx in range(len(labels)):
        name  = labels[idx].replace("_", " ")
        score = float(scores[idx])
        color = CLASS_COLORS[idx]
        by    = py + 16 + idx * bar_gap
        put_text(frame, name, px+10, by, scale=0.45, color=color)
        draw_bar(frame, px+10, by+4, pw-80, 14, score, color)
        put_text(frame, f"{score:.1%}", px+pw-65, by+14,
                 scale=0.44, color=color)

    # ── Info panel ────────────────────────────────────────────
    iy = h - 108
    draw_rounded_rect(frame, 10, iy, 240, iy+98, COLOR_BG)
    fps_color = COLOR_GREEN if fps >= 20 else COLOR_ORANGE

    put_text(frame, f"Display FPS : {fps:.1f}",          20, iy+20, color=fps_color)
    put_text(frame, f"Infer time  : {pred_ms:.0f}ms",    20, iy+40, color=COLOR_WHITE, scale=0.48)
    put_text(frame, f"Interval    : {PREDICT_EVERY}s",   20, iy+60, color=COLOR_GRAY,  scale=0.48)
    if frozen:
        put_text(frame, "[ FROZEN ]", 20, iy+98, color=COLOR_FROZEN, scale=0.5)

    # ── Thread indicator ──────────────────────────────────────
    put_text(frame, "INFER",  w-68, iy+20, scale=0.4, color=COLOR_GRAY)
    put_text(frame, "THREAD", w-72, iy+36, scale=0.4, color=COLOR_GRAY)
    cv2.circle(frame, (w-20, iy+22), 7, COLOR_GREEN, -1)

    # ── Controls ──────────────────────────────────────────────
    hints = ["Q/ESC: Quit", "SPACE: Freeze", "S: Save"]
    hx    = w - 155
    hy    = h - 10 - len(hints) * 20
    draw_rounded_rect(frame, hx-8, hy-14, w-8, h-6, COLOR_BG)
    for i, hint in enumerate(hints):
        put_text(frame, hint, hx, hy + i*20, scale=0.44, color=COLOR_GRAY)

    if frozen:
        put_text(frame, "[ FROZEN ]", w//2-65, h-18,
                 scale=0.8, color=COLOR_FROZEN, thickness=2)

    return frame

# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────
def main():
    for path in [TFLITE_PATH, SCALER_PATH, LABEL_MAP_PATH]:
        if not os.path.exists(path):
            print(f"[ERROR] File not found: {path}")
            print("  Please train the model first: python train_model.py")
            return

    os.makedirs(SAVE_DIR, exist_ok=True)

    print("\n  Loading resources...")
    labels      = load_labels(LABEL_MAP_PATH)
    scaler      = joblib.load(SCALER_PATH)
    interpreter = load_model(TFLITE_PATH)
    n_classes   = len(labels)

    print(f"  Classes : {list(labels.values())}")

    # ── Open camera ───────────────────────────────────────────
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera {CAMERA_INDEX}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAPTURE_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_H)

    # ── Shared state ──────────────────────────────────────────
    state = SharedState(n_classes)

    # ── Start inference thread ────────────────────────────────
    infer_thread = threading.Thread(
        target=inference_worker,
        args=(state, interpreter, scaler),
        daemon=True,
        name="InferenceThread"
    )
    infer_thread.start()
    print("  Inference thread started.")
    print("  Controls: SPACE=Freeze  S=Save  Q/ESC=Quit\n")

    # ── Display state ─────────────────────────────────────────
    fps    = 0.0
    t_prev = time.time()

    # ── Main loop (display thread) ────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Camera read failed")
            break

        # Push latest frame to shared state
        with state.lock:
            if not state.frozen:
                state.latest_frame = frame.copy()

        # Draw overlay
        display = frame.copy() if not state.frozen else state.frozen_frame.copy()
        display = draw_overlay(display, state, labels, fps)

        # Resize for display
        display = cv2.resize(display, (DISPLAY_W, DISPLAY_H))
        cv2.imshow("MintFinder", display)

        # FPS
        t_now  = time.time()
        fps    = 1.0 / max(t_now - t_prev, 1e-6)
        t_prev = t_now

        # Keys
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q'), 27):
            break

        elif key == ord(' '):
            with state.lock:
                state.frozen = not state.frozen
                if state.frozen:
                    state.frozen_frame = frame.copy()
                    print("  [INFO] Frozen")
                else:
                    print("  [INFO] Resumed")

        elif key in (ord('s'), ord('S')):
            with state.lock:
                scores = state.scores.copy()
            top_idx  = int(np.argmax(scores))
            top_conf = float(scores[top_idx])
            top_name = labels[top_idx]
            ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
            fname = os.path.join(
                SAVE_DIR, f"{ts}_{top_name}_{top_conf:.2f}.jpg"
            )
            cv2.imwrite(fname, display)
            print(f"  [SAVED] {fname}")
            # Flash saved message
            flash = display.copy()
            put_text(flash, "SAVED!", DISPLAY_W//2-55, DISPLAY_H//2,
                     scale=1.5, color=COLOR_GREEN, thickness=3)
            cv2.imshow("MintFinder", flash)
            cv2.waitKey(500)

    # ── Cleanup ───────────────────────────────────────────────
    state.running = False
    infer_thread.join(timeout=2.0)
    cap.release()
    cv2.destroyAllWindows()
    print("\n  Bye!")


if __name__ == "__main__":
    main()
"""
Edge AI - Indian Sign Language (ISL) Translator
Flask backend: streams webcam, detects hand landmarks with MediaPipe,
classifies gestures with a TensorFlow model, and exposes endpoints
for sentence building and offline text-to-speech via pyttsx3.
"""

import os
import csv
import threading
import time
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
from flask import Flask, render_template, Response, jsonify, request

# Optional: TensorFlow is only required once a model has been trained.
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

# Optional: pyttsx3 for offline TTS. On headless devices this may fail;
# the /speak endpoint will simply return an error in that case.
try:
    import pyttsx3
    TTS_AVAILABLE = True
except Exception:
    TTS_AVAILABLE = False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_PATH = os.path.join("model", "isl_model.h5")
LABELS_PATH = os.path.join("model", "labels.txt")
CAMERA_INDEX = 0
PREDICTION_SMOOTHING = 8         # frames of majority voting
PREDICTION_HOLD_SECONDS = 1.2    # how long the same sign must be stable to commit
MIN_CONFIDENCE = 0.80            # confidence threshold to commit a sign

app = Flask(__name__)

# ---------------------------------------------------------------------------
# MediaPipe hand detector
# ---------------------------------------------------------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5,
)


# ---------------------------------------------------------------------------
# Model + labels
# ---------------------------------------------------------------------------
model = None
labels = []

def load_model():
    """Load the trained Keras model and label list (if present)."""
    global model, labels
    if TF_AVAILABLE and os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"[INFO] Loaded model from {MODEL_PATH}")
    else:
        print("[WARN] No trained model found - predictions disabled.")
    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH, "r", encoding="utf-8") as f:
            labels = [line.strip() for line in f if line.strip()]
        print(f"[INFO] Loaded {len(labels)} labels.")
    else:
        print("[WARN] labels.txt missing - predictions will show indices only.")

load_model()


# ---------------------------------------------------------------------------
# Camera + shared state
# ---------------------------------------------------------------------------
class CameraStream:
    """Thread-safe singleton webcam wrapper."""

    def __init__(self):
        self.cap = None
        self.lock = threading.Lock()
        self.running = False

    def start(self):
        with self.lock:
            if not self.running:
                self.cap = cv2.VideoCapture(CAMERA_INDEX)
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.running = self.cap.isOpened()
        return self.running

    def stop(self):
        with self.lock:
            self.running = False
            if self.cap is not None:
                self.cap.release()
                self.cap = None

    def read(self):
        with self.lock:
            if not self.running or self.cap is None:
                return False, None
            return self.cap.read()


camera = CameraStream()

# Shared prediction state used by both the MJPEG stream and the /status endpoint
state_lock = threading.Lock()
state = {
    "current_sign": "",
    "confidence": 0.0,
    "sentence": "",
    "last_committed": "",
}

recent_predictions = deque(maxlen=PREDICTION_SMOOTHING)
stable_since = None
stable_label = None


# ---------------------------------------------------------------------------
# Landmark utilities
# ---------------------------------------------------------------------------
def landmarks_to_vector(hand_landmarks):
    """Flatten 21 landmarks (x, y, z) and normalize relative to the wrist."""
    coords = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32,
    )
    wrist = coords[0].copy()
    coords -= wrist  # translate so wrist = origin
    max_val = np.max(np.linalg.norm(coords, axis=1))
    if max_val > 0:
        coords /= max_val  # scale invariance
    return coords.flatten()  # 63-dim vector


def predict(vector):
    """Run the TF model on a single landmark vector."""
    if model is None:
        return None, 0.0
    preds = model.predict(vector.reshape(1, -1), verbose=0)[0]
    idx = int(np.argmax(preds))
    conf = float(preds[idx])
    label = labels[idx] if idx < len(labels) else str(idx)
    return label, conf


def commit_sign(label):
    """Append a stable sign to the sentence. 'space' inserts a space,
    'del' removes last character."""
    with state_lock:
        if label.lower() == "space":
            state["sentence"] += " "
        elif label.lower() in ("del", "delete"):
            state["sentence"] = state["sentence"][:-1]
        else:
            state["sentence"] += label
        state["last_committed"] = label


# ---------------------------------------------------------------------------
# Frame generator (MJPEG)
# ---------------------------------------------------------------------------
def generate_frames():
    global stable_since, stable_label

    while True:
        if not camera.running:
            # Send a blank placeholder so the <img> tag stays alive
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(blank, "Camera stopped", (170, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
            _, buf = cv2.imencode(".jpg", blank)
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + buf.tobytes() + b"\r\n")
            time.sleep(0.1)
            continue

        ok, frame = camera.read()
        if not ok or frame is None:
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands_detector.process(rgb)

        current_label, current_conf = "", 0.0

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            vec = landmarks_to_vector(hand)
            label, conf = predict(vec)
            if label is not None:
                current_label, current_conf = label, conf
                recent_predictions.append(label)

                # majority-vote smoothing
                if len(recent_predictions) == recent_predictions.maxlen:
                    most_common = max(set(recent_predictions),
                                      key=recent_predictions.count)
                    if (most_common == label and conf >= MIN_CONFIDENCE):
                        if stable_label != label:
                            stable_label = label
                            stable_since = time.time()
                        elif (time.time() - stable_since) >= PREDICTION_HOLD_SECONDS:
                            commit_sign(label)
                            stable_since = time.time() + 1e6  # block re-fire
                    else:
                        stable_label = None
                        stable_since = None
        else:
            recent_predictions.clear()
            stable_label = None
            stable_since = None

        with state_lock:
            state["current_sign"] = current_label
            state["confidence"] = round(current_conf, 3)

        # Overlay text
        cv2.rectangle(frame, (0, 0), (640, 40), (0, 0, 0), -1)
        overlay = f"{current_label}  ({current_conf*100:.1f}%)" if current_label else "No hand"
        cv2.putText(frame, overlay, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 120), 2)

        _, buf = cv2.imencode(".jpg", frame)
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
               + buf.tobytes() + b"\r\n")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/start", methods=["POST"])
def start():
    ok = camera.start()
    return jsonify({"running": ok})


@app.route("/stop", methods=["POST"])
def stop():
    camera.stop()
    return jsonify({"running": False})


@app.route("/status")
def status():
    with state_lock:
        return jsonify(state)


@app.route("/clear", methods=["POST"])
def clear():
    with state_lock:
        state["sentence"] = ""
    return jsonify({"sentence": ""})


@app.route("/delete", methods=["POST"])
def delete():
    with state_lock:
        state["sentence"] = state["sentence"][:-1]
        return jsonify({"sentence": state["sentence"]})


@app.route("/append", methods=["POST"])
def append():
    """Manually append the current sign (useful if auto-commit is too slow)."""
    with state_lock:
        sign = state["current_sign"]
        if sign:
            commit_sign(sign)
        return jsonify({"sentence": state["sentence"]})


@app.route("/speak", methods=["POST"])
def speak():
    if not TTS_AVAILABLE:
        return jsonify({"ok": False, "error": "pyttsx3 not available"}), 500
    text = request.json.get("text", "") if request.is_json else ""
    if not text:
        with state_lock:
            text = state["sentence"]
    if not text.strip():
        return jsonify({"ok": False, "error": "empty text"}), 400

    def _say(t):
        try:
            engine = pyttsx3.init()
            engine.say(t)
            engine.runAndWait()
        except Exception as e:
            print("[TTS ERROR]", e)

    threading.Thread(target=_say, args=(text,), daemon=True).start()
    return jsonify({"ok": True, "spoken": text})


if __name__ == "__main__":
    # threaded=True allows the MJPEG stream + AJAX endpoints to run in parallel
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)

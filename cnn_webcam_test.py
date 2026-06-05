import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp

# Load CNN Model
model = tf.keras.models.load_model("asl_cnn_model.h5")

# Labels
labels = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
    'U', 'V', 'W', 'X', 'Y', 'Z', 'del', 'nothing', 'space'
]

# MediaPipe Setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Webcam
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to access camera")
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        for hand in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            h, w, _ = frame.shape

            xs = [lm.x for lm in hand.landmark]
            ys = [lm.y for lm in hand.landmark]

            x1 = int(min(xs) * w) - 20
            y1 = int(min(ys) * h) - 20

            x2 = int(max(xs) * w) + 20
            y2 = int(max(ys) * h) + 20

            x1 = max(0, x1)
            y1 = max(0, y1)

            x2 = min(w, x2)
            y2 = min(h, y2)

            roi = frame[y1:y2, x1:x2]

            if roi.size != 0:

                # Preprocess Image
                img = cv2.resize(roi, (64, 64))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = img.astype("float32") / 255.0
                img = np.expand_dims(img, axis=0)

                # Predict
                pred = model.predict(img, verbose=0)[0]

                confidence = np.max(pred)
                idx = np.argmax(pred)

                if confidence < 0.70:
                    label = "Unknown"
                else:
                    label = labels[idx]

                confidence = confidence * 100

                # Draw Box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                # Display Prediction
                cv2.putText(
                    frame,
                    f"{label} {confidence:.2f}%",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

    cv2.imshow("ASL CNN Test", frame)

    key = cv2.waitKey(1)

    if key == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
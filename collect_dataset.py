"""
Dataset collection module for Indian Sign Language.

Run:   python collect_dataset.py --label A --samples 200
Press: 'c' to capture a single sample, 'a' to auto-capture continuously,
       's' to stop auto-capture, 'q' to quit.

Output: dataset/<LABEL>.csv  -- each row = 63 floats (21 landmarks x xyz)
"""

import argparse
import csv
import os
import time

import cv2
import numpy as np
import mediapipe as mp

DATASET_DIR = "dataset"


def landmarks_to_vector(hand_landmarks):
    coords = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32,
    )
    wrist = coords[0].copy()
    coords -= wrist
    max_val = np.max(np.linalg.norm(coords, axis=1))
    if max_val > 0:
        coords /= max_val
    return coords.flatten()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="Sign label (e.g. A, B, HELLO)")
    parser.add_argument("--samples", type=int, default=200, help="Auto-capture target")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(DATASET_DIR, exist_ok=True)
    csv_path = os.path.join(DATASET_DIR, f"{args.label}.csv")
    file_mode = "a" if os.path.exists(csv_path) else "w"
    out_file = open(csv_path, file_mode, newline="")
    writer = csv.writer(out_file)

    cap = cv2.VideoCapture(args.camera)
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.6)

    auto = False
    count = 0
    last_auto = 0.0

    print(f"[INFO] Saving samples to {csv_path}")
    print("[KEYS] c=capture | a=auto-on | s=auto-off | q=quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        vec = None
        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            vec = landmarks_to_vector(hand)

        if auto and vec is not None and time.time() - last_auto > 0.08:
            writer.writerow(vec.tolist())
            count += 1
            last_auto = time.time()
            if count >= args.samples:
                auto = False
                print(f"[INFO] Reached {args.samples} samples.")

        info = f"Label: {args.label} | Saved: {count} | Auto: {auto}"
        cv2.putText(frame, info, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 120), 2)
        cv2.imshow("ISL Dataset Collector", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c") and vec is not None:
            writer.writerow(vec.tolist())
            count += 1
            print(f"[INFO] Captured sample {count}")
        elif key == ord("a"):
            auto = True
        elif key == ord("s"):
            auto = False

    out_file.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"[DONE] Wrote {count} samples to {csv_path}")


if __name__ == "__main__":
    main()

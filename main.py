"""Run this file:  python main.py"""
import os
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from app import App

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
CAMERA = 0          # try 1 if the wrong camera opens
# press h if left and right are mixed up; the choice is remembered
SWAP_FILE = os.path.join(HERE, "swap_hands.txt")


def load_detector():
    if not os.path.exists(MODEL):
        print("Downloading the hand model (only the first time)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL + ".part")
        os.replace(MODEL + ".part", MODEL)
    with open(MODEL, "rb") as f:  # reading bytes avoids Windows path problems
        data = f.read()
    options = vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_buffer=data),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def read_hands(result, width, height, swap):
    found = []
    for points, side in zip(result.hand_landmarks, result.handedness):
        p = np.array([[lm.x * width, lm.y * height] for lm in points])
        name = side[0].category_name.lower()
        # the picture is mirrored before detection, like a selfie
        if swap:
            name = "right" if name == "left" else "left"
        found.append((name, p))
    if len(found) == 2 and found[0][0] == found[1][0]:
        found.sort(key=lambda h: h[1][0][0])
        found = [("left", found[0][1]), ("right", found[1][1])]
    return dict(found)


def main():
    detector = load_detector()
    cap = cv2.VideoCapture(CAMERA)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise SystemExit("Camera not found. Close Zoom/Meet, or change CAMERA in main.py")

    app, swap, start, last_ms = None, os.path.exists(SWAP_FILE), time.time(), -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        app = app or App(w, h)
        now = time.time()
        ms = max(int((now - start) * 1000), last_ms + 1)
        last_ms = ms
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        hands = read_hands(detector.detect_for_video(image, ms), w, h, swap)

        app.update(hands, now)
        app.render(frame, now)
        for name, p in hands.items():  # small label on each hand
            x, y = p[0].astype(int)
            cv2.circle(frame, tuple(p[8].astype(int)), 8, (0, 255, 255), 2)
            cv2.putText(frame, name, (int(x) - 25, int(y) + 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)
        cv2.imshow("Air Canvas", frame)

        key = cv2.waitKey(1)
        key = key & 0xFF if key >= 0 else -1
        if key == ord("h") and not app.editing:
            swap = not swap
            if swap:
                open(SWAP_FILE, "w").close()
            elif os.path.exists(SWAP_FILE):
                os.remove(SWAP_FILE)
        elif key == ord("s") and not app.editing:
            name = os.path.join(HERE, f"canvas_{int(now)}.png")
            cv2.imencode(".png", frame)[1].tofile(name)
            app.say("Saved screenshot", now)
        elif not app.key(key):
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.close()


if __name__ == "__main__":
    main()

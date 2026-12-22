"""Hand tracking + ASCII ring, using only a laptop webcam. Press q or Esc to quit."""
import math, random, time, urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

MODEL = Path(__file__).with_name("hand_landmarker.task")
URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
       "hand_landmarker/float16/1/hand_landmarker.task")

W, H_CAM, H_FX = 640, 360, 480
BONES = [(0,1),(1,2),(2,3),(3,4), (0,5),(5,6),(6,7),(7,8), (5,9),(9,10),(10,11),(11,12),
         (9,13),(13,14),(14,15),(15,16), (13,17),(17,18),(18,19),(19,20), (0,17)]
STARS = [(random.randrange(W), random.randrange(H_FX), random.randint(60, 200))
         for _ in range(150)]


def crop_to(frame, w, h):
    """Center-crop to the target shape so hands are not stretched."""
    fh, fw = frame.shape[:2]
    if fw / fh > w / h:
        nw = int(fh * w / h)
        x = (fw - nw) // 2
        frame = frame[:, x:x + nw]
    else:
        nh = int(fw * h / w)
        y = (fh - nh) // 2
        frame = frame[y:y + nh]
    return cv2.resize(frame, (w, h))


def draw_hand(img, pts):
    for a, b in BONES:
        cv2.line(img, pts[a], pts[b], (255, 255, 255), 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        r = 6 if i in (4, 8, 12, 16, 20) else 4
        cv2.circle(img, p, r, (255, 255, 255), -1, cv2.LINE_AA)


def openness(pts):
    """About 0 for a fist, 1 for an open hand (independent of camera distance)."""
    palm = math.dist(pts[0], pts[9]) or 1
    tips = sum(math.dist(pts[0], pts[i]) for i in (8, 12, 16, 20)) / 4
    return float(np.clip((tips / palm - 0.9) / 1.0, 0, 1))


def draw_ring(panel, size, tilt, spin):
    big, small = 60 + 140 * size, 12 + 28 * size
    cells = {}  # one character per grid cell, nearest point wins
    for i in range(220):
        u = i / 220 * math.tau + spin
        for j in range(24):
            v = j / 24 * math.tau
            r = big + small * math.cos(v)
            x, y, z = r * math.cos(u), small * math.sin(v), r * math.sin(u)
            y, z = (y * math.cos(tilt) - z * math.sin(tilt),
                    y * math.sin(tilt) + z * math.cos(tilt))
            key = (int(W / 2 + x) // 6, int(H_FX * 0.5 + y) // 8)
            if key not in cells or z < cells[key][0]:
                cells[key] = (z, u - spin)
    for (cx, cy), (z, u) in cells.items():
        light = float(np.clip(0.65 - z / 500, 0.2, 1))
        color = tuple(int(light * (170 + 85 * math.sin(u * 2 + k))) for k in (0, 2, 4))
        ch = ".:-=+*#@"[int(light * 7)]
        cv2.putText(panel, ch, (cx * 6, cy * 8), cv2.FONT_HERSHEY_PLAIN, 0.7, color, 1)


def main():
    if not MODEL.exists():
        print("Downloading hand model (first run only)...")
        urllib.request.urlretrieve(URL, MODEL)

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL.read_bytes()),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2)

    cap = cv2.VideoCapture(0)  # 0 = built-in laptop camera
    if not cap.isOpened():
        raise SystemExit("Cannot open the camera. Check permissions or try index 1.")

    size, tilt, spin = 0.5, 1.1, 0.0
    start, last_ms = time.monotonic(), -1
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cam = crop_to(cv2.flip(frame, 1), W, H_CAM)  # mirror view
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(cam, cv2.COLOR_BGR2RGB))
            ms = max(int((time.monotonic() - start) * 1000), last_ms + 1)
            last_ms = ms
            result = tracker.detect_for_video(image, ms)

            hands = [[(int(p.x * W), int(p.y * H_CAM)) for p in h]
                     for h in result.hand_landmarks]
            for pts in hands:
                draw_hand(cam, pts)

            if hands:
                # Open/close hands = ring size. Move hands up/down = tilt.
                want_size = sum(map(openness, hands)) / len(hands)
                height = sum(h[9][1] for h in hands) / len(hands) / H_CAM
                size += (want_size - size) * 0.2  # smoothing
                tilt += (0.3 + 1.5 * height - tilt) * 0.2
            spin += 0.03

            panel = np.full((H_FX, W, 3), (28, 22, 20), np.uint8)
            for x, y, b in STARS:
                cv2.circle(panel, (x, y), 1, (b, b, b), -1)
            draw_ring(panel, size, tilt, spin)

            cv2.imshow("Hand Magic", np.vstack([cam, panel]))
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

model_path = 'gesture_recognizer.task'

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17), (5, 17),
]

GREEN = (0, 255, 0)
RED = (0, 0, 255)


def draw_hands(frame, result):
    if result is None or not result.hand_landmarks:
        return

    h, w = frame.shape[:2]
    for hand_landmarks in result.hand_landmarks:
        points = [
            (int(lm.x * w), int(lm.y * h))
            for lm in hand_landmarks
        ]

        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, points[start], points[end], GREEN, 2)

        for x, y in points:
            cv2.circle(frame, (x, y), 4, RED, -1)


options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
)

with HandLandmarker.create_from_options(options) as landmarker:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError('Cannot open webcam')

    start_time_s = time.time()
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print('Ignoring empty camera frame.')
            continue

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        frame_timestamp_ms = int((time.time() - start_time_s) * 1000)
        result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
        draw_hands(frame, result)

        cv2.imshow('MediaPipe Hands', cv2.flip(frame, 1))
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

"""Show detected hand landmarks on the webcam feed (a quick MediaPipe check).

    python src/features/hand_detection.py        # Q to quit
"""

import time

import cv2

from landmarks import HAND_CONNECTIONS, create_landmarker, detect


def main():
    landmarker, mp = create_landmarker(video=True)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open the webcam.")
    print("Show your hand to the camera. Press Q to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            lm, hand = detect(landmarker, mp, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), int(time.time() * 1000))
            if lm is not None:
                h, w = frame.shape[:2]
                pts = [(int(x * w), int(y * h)) for x, y, _ in lm]
                for a, b in HAND_CONNECTIONS:
                    cv2.line(frame, pts[a], pts[b], (80, 200, 120), 2)
            view = cv2.flip(frame, 1)
            cv2.putText(view, f"Hand: {hand or 'none'}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.imshow("Hand detection", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()

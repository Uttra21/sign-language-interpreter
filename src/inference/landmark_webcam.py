"""Real-time ASL fingerspelling with a webcam.

    python src/inference/landmark_webcam.py            # default camera
    python src/inference/landmark_webcam.py --camera 1

Hold a letter steady for about a second to add it to the text line.
"space" and "del" signs insert a space or delete the last character.
Keys: Q quit, C clear text.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "features"))
sys.path.insert(0, str(ROOT / "src" / "models"))
from landmarks import HAND_CONNECTIONS, create_landmarker, detect, normalise  # noqa: E402
from predictor import LandmarkClassifier, Smoother  # noqa: E402

HOLD_SECONDS = 1.0


def draw_hand(frame, lm, mirrored):
    h, w = frame.shape[:2]
    pts = [(int((1 - x if mirrored else x) * w), int(y * h)) for x, y, _ in lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (80, 200, 120), 2)
    for p in pts:
        cv2.circle(frame, p, 3, (255, 255, 255), -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", default=str(ROOT / "models" / "asl_landmark_best.pth"))
    args = ap.parse_args()

    clf = LandmarkClassifier(args.model)
    landmarker, mp = create_landmarker(video=True)
    smoother = Smoother()
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Could not open the webcam. Check camera permissions or try --camera 1.")

    text, held, held_since, committed = "", None, 0.0, None
    t0, fps = time.time(), 0.0
    print("Webcam started. Q quit, C clear text.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Could not read a frame from the webcam.")
                break
            now = time.time()
            # The model sees the unmirrored frame (as in training); the display is mirrored.
            lm, hand = detect(landmarker, mp, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), int(now * 1000))
            view = cv2.flip(frame, 1)

            top = []
            if lm is not None:
                top = clf.top_k(normalise(lm, hand))
                draw_hand(view, lm, mirrored=True)
            stable = smoother.update(top[0][0] if top else None, top[0][1] if top else 0.0)

            # Add a letter once it has been stable for HOLD_SECONDS
            if stable != held:
                held, held_since = stable, now
                if stable is None:
                    committed = None
            elif stable is not None and stable != committed and now - held_since >= HOLD_SECONDS:
                text = text[:-1] if stable == "del" else text + (" " if stable == "space" else stable)
                committed = stable

            fps = 0.9 * fps + 0.1 / max(now - t0, 1e-6)
            t0 = now
            cv2.rectangle(view, (0, 0), (view.shape[1], 110), (0, 0, 0), -1)
            label = stable or ("No hand" if lm is None else "…")
            cv2.putText(view, f"Sign: {label}", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            if top:
                cv2.putText(view, "  ".join(f"{c} {p:.0%}" for c, p in top), (15, 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(view, f"Text: {text[-40:]}", (15, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 220, 255), 2)
            cv2.putText(view, f"{fps:.0f} fps  |  Q quit  C clear", (15, view.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow("ASL Fingerspelling", view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                text = ""
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()
        print("Text:", text)


if __name__ == "__main__":
    main()

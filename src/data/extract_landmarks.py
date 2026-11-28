"""Extract normalised hand-landmark features for the train / validation / test splits.

    python src/data/extract_landmarks.py

Reads data/processed/{train,validation,test}.csv (from create_splits.py) and writes
data/landmarks/*_landmarks.csv with columns label, x0, y0, z0, ... z20.
Uses the same MediaPipe Tasks landmarker and normalisation as the webcam
interpreter and the browser demo (src/features/landmarks.py).
"""

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "features"))
from landmarks import create_landmarker, detect, normalise  # noqa: E402

SPLITS = {"train": "train_landmarks.csv", "validation": "validation_landmarks.csv", "test": "test_landmarks.csv"}
OUT_DIR = ROOT / "data" / "landmarks"
HEADER = ["label"] + [f"{a}{i}" for i in range(21) for a in "xyz"]


def resolve(path):
    p = Path(str(path).replace("\\", "/"))
    return p if p.is_absolute() else ROOT / p


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    landmarker, mp = create_landmarker(video=False)
    for split, out_name in SPLITS.items():
        df = pd.read_csv(ROOT / "data" / "processed" / f"{split}.csv")
        ok = no_hand = missing = 0
        with open(OUT_DIR / out_name, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(HEADER)
            for _, row in df.iterrows():
                path = resolve(row["image_path"])
                if not path.exists():
                    missing += 1
                    continue
                lm, hand = detect(landmarker, mp, np.asarray(Image.open(path).convert("RGB")))
                if lm is None:
                    no_hand += 1
                    continue
                w.writerow([row["label"]] + normalise(lm, hand).round(6).tolist())
                ok += 1
                if ok % 2000 == 0:
                    print(f"{split}: {ok:,}")
        total = ok + no_hand
        print(f"{split}: {ok:,} saved | no hand detected {no_hand:,} ({no_hand / max(total, 1):.1%}) | missing {missing:,}")
    landmarker.close()


if __name__ == "__main__":
    main()

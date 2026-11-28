"""Evaluate the landmark model on an independent image folder (one sub-folder per letter).

The Kaggle ASL Alphabet test split is made of near-duplicate video frames of the
training images, so it overstates real-world accuracy. This script measures
performance on a different dataset with different signers and backgrounds, e.g.
the Roboflow "American Sign Language Letters" set:

    python src/models/evaluate_external.py path/to/asl_letters

Results go to results/external_eval.csv and results/external_confusion_matrix.png.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "features"))
sys.path.insert(0, str(ROOT / "src" / "models"))
from landmarks import create_landmarker, detect, normalise  # noqa: E402
from predictor import LandmarkClassifier  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--model", default=str(ROOT / "models" / "asl_landmark_best.pth"))
    args = ap.parse_args()

    clf = LandmarkClassifier(args.model)
    landmarker, mp = create_landmarker(video=False)
    rows = []
    files = sorted(p for p in Path(args.folder).glob("*/*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for i, f in enumerate(files, 1):
        rgb = np.asarray(Image.open(f).convert("RGB"))
        lm, hand = detect(landmarker, mp, rgb)
        row = {"file": str(f), "true": f.parent.name, "detected": lm is not None}
        if lm is not None:
            top = clf.top_k(normalise(lm, hand), k=3)
            row.update(pred=top[0][0], confidence=top[0][1], top3=" ".join(c for c, _ in top))
        rows.append(row)
        if i % 100 == 0:
            print(f"{i}/{len(files)}")
    landmarker.close()

    df = pd.DataFrame(rows)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "external_eval.csv", index=False)

    det = df[df.detected]
    acc = (det.pred == det.true).mean()
    top3 = det.apply(lambda r: r.true in str(r.top3).split(), axis=1).mean()
    print(f"\nImages: {len(df)} | hand detected: {len(det)} ({len(det) / len(df):.1%})")
    print(f"Top-1 accuracy on detected hands: {acc:.1%} | top-3: {top3:.1%}")
    print(f"Top-1 accuracy over all images (no hand = wrong): {acc * len(det) / len(df):.1%}")
    per = det.assign(ok=det.pred == det.true).groupby("true").ok.mean().sort_values()
    print("\nHardest letters:", ", ".join(f"{k} {v:.0%}" for k, v in per.head(6).items()))
    print("Easiest letters:", ", ".join(f"{k} {v:.0%}" for k, v in per.tail(6).items()))

    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    labels = sorted(df.true.unique())
    cm = confusion_matrix(det.true, det.pred, labels=labels)
    plt.figure(figsize=(10, 9))
    plt.imshow(cm, cmap="Blues")
    plt.xticks(range(len(labels)), labels)
    plt.yticks(range(len(labels)), labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"External test set — top-1 {acc:.1%} on {len(det)} detected hands")
    for (r, c), v in np.ndenumerate(cm):
        if v:
            plt.text(c, r, v, ha="center", va="center", fontsize=7,
                     color="white" if v > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig(out / "external_confusion_matrix.png", dpi=130)
    print("\nSaved results/external_eval.csv and results/external_confusion_matrix.png")


if __name__ == "__main__":
    main()

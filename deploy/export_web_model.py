"""Export the landmark classifier for the browser demo.

    python deploy/export_web_model.py

Writes docs/landmark_model.json: the layer weights as plain arrays, run by a
few lines of JavaScript in docs/index.html. Checks the JS-equivalent maths
against PyTorch before writing.
"""

import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "models" / "asl_landmark_best.pth"
OUT = ROOT / "docs" / "landmark_model.json"


def main():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = {k: v.numpy().astype(np.float64) for k, v in ck["model_state_dict"].items() if "num_batches" not in k}
    eps = 1e-5
    layers = []
    # network: 0 Linear, 1 ReLU, 2 BN, 3 Dropout, 4 Linear, 5 ReLU, 6 BN, 7 Dropout, 8 Linear
    for lin, bn in [("0", "2"), ("4", "6"), ("8", None)]:
        layer = {"W": sd[f"network.{lin}.weight"].round(7).tolist(), "b": sd[f"network.{lin}.bias"].round(7).tolist(),
                 "relu": bn is not None}
        if bn:
            scale = sd[f"network.{bn}.weight"] / np.sqrt(sd[f"network.{bn}.running_var"] + eps)
            layer["bn_scale"] = scale.round(7).tolist()
            layer["bn_shift"] = (sd[f"network.{bn}.bias"] - sd[f"network.{bn}.running_mean"] * scale).round(7).tolist()
        layers.append(layer)
    classes = [ck["index_to_class"][i] for i in range(len(ck["index_to_class"]))]

    # Verify: same maths in NumPy vs PyTorch
    import sys
    sys.path.insert(0, str(ROOT / "src" / "models"))
    from landmark_model import ASLLandmarkNet
    m = ASLLandmarkNet(len(classes))
    m.load_state_dict(ck["model_state_dict"])
    m.eval()
    x = np.random.default_rng(0).normal(0, 0.5, (16, 63))
    h = x
    for L in layers:
        h = h @ np.array(L["W"]).T + np.array(L["b"])
        if L["relu"]:
            h = np.maximum(h, 0) * np.array(L["bn_scale"]) + np.array(L["bn_shift"])
    with torch.no_grad():
        ref = m(torch.tensor(x, dtype=torch.float32)).numpy()
    diff = float(np.abs(ref - h).max())
    assert diff < 1e-3, diff

    OUT.parent.mkdir(exist_ok=True)
    meta = {}
    summary = ROOT / "results" / "retrain_summary.json"
    if summary.exists():
        d = json.loads(summary.read_text())["deployed"]
        meta = {"external_top1": round(d["top1"], 4), "external_top3": round(d["top3"], 4)}
    OUT.write_text(json.dumps({"classes": classes, "canonical_hand": "Right", "layers": layers, "metrics": meta}))
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} kB); max diff vs PyTorch {diff:.1e}")


if __name__ == "__main__":
    main()

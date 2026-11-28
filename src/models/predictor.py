"""Load the landmark classifier and turn features into letter predictions."""

from __future__ import annotations

import sys
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from landmark_model import ASLLandmarkNet  # noqa: E402

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "asl_landmark_best.pth"


class LandmarkClassifier:
    def __init__(self, path: str | Path = DEFAULT_MODEL, device: str = "cpu"):
        ckpt = torch.load(path, map_location=device, weights_only=False)
        self.index_to_class = {int(k): v for k, v in ckpt["index_to_class"].items()}
        self.model = ASLLandmarkNet(num_classes=len(self.index_to_class)).to(device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def probabilities(self, features: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(np.atleast_2d(features), dtype=torch.float32, device=self.device)
        return torch.softmax(self.model(x), dim=1).cpu().numpy()

    def top_k(self, features: np.ndarray, k: int = 3):
        p = self.probabilities(features)[0]
        idx = np.argsort(p)[::-1][:k]
        return [(self.index_to_class[int(i)], float(p[i])) for i in idx]


class Smoother:
    """Majority vote over the last N confident frames, so the label does not flicker."""

    def __init__(self, window: int = 10, min_confidence: float = 0.6, min_share: float = 0.6):
        self.buf = deque(maxlen=window)
        self.min_confidence, self.min_share = min_confidence, min_share

    def update(self, label: str | None, confidence: float = 0.0) -> str | None:
        self.buf.append(label if label is not None and confidence >= self.min_confidence else None)
        votes = Counter(x for x in self.buf if x is not None)
        if not votes:
            return None
        best, n = votes.most_common(1)[0]
        return best if n / self.buf.maxlen >= self.min_share else None

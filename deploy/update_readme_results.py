"""Fill the README's retraining results table from results/retrain_summary.json.

    python deploy/update_readme_results.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START, END = "<!-- RETRAIN:START -->", "<!-- RETRAIN:END -->"
NAMES = {
    "kaggle": "Kaggle only, no augmentation (original recipe)",
    "kaggle_aug": "Kaggle only + augmentation",
    "aslnow_aug": "ASLNow! only + augmentation",
    "combined_aug": "**Kaggle + ASLNow! + augmentation (deployed)**",
}


def main():
    s = json.loads((ROOT / "results" / "retrain_summary.json").read_text())
    pct = lambda v, e: f"{v * 100:.1f} ± {e * 100:.1f}"
    lines = [
        f"Independent test set: {s['n_external']} photos, hand detected in {s['detected'] * 100:.1f}%. "
        f"Mean ± std over {len(s['seeds'])} seed{'s' if len(s['seeds']) != 1 else ''}.",
        "",
        "| Training setup | Top-1 | Top-3 | Top-1 over all photos |",
        "|---|---:|---:|---:|",
    ]
    for k, name in NAMES.items():
        r = s["setups"].get(k)
        if r:
            lines.append(f"| {name} | {pct(r['top1'], r['top1_std'])} | {pct(r['top3'], r['top3_std'])} | "
                         f"{r['overall_top1'] * 100:.1f} |")
    d = s["deployed"]
    lines += ["", f"The deployed model (seed {d['seed']}) scores **{d['top1'] * 100:.1f}% top-1** and "
                  f"**{d['top3'] * 100:.1f}% top-3** on detected hands."]
    text = "\n".join(lines)
    readme = ROOT / "README.md"
    r = readme.read_text()
    a, b = r.index(START) + len(START), r.index(END)
    readme.write_text(r[:a] + "\n" + text + "\n" + r[b:])
    print(text)


if __name__ == "__main__":
    main()

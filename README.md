# Real-Time Sign Language Interpreter

[![Live demo](https://img.shields.io/badge/Live%20demo-webcam%20in%20your%20browser-6b4fd8)](https://uttra21.github.io/sign-language-interpreter/)

Recognises the American Sign Language (ASL) fingerspelling alphabet from a webcam. MediaPipe detects 21 hand landmarks per frame, and a small neural network trained on those landmarks predicts the letter. Holding a letter steady types it, and the *space* and *del* signs edit the text.

The [live demo](https://uttra21.github.io/sign-language-interpreter/) runs the whole pipeline in the browser: MediaPipe Hand Landmarker in WebAssembly plus the trained network in plain JavaScript. No video leaves the device.

The project also includes a CNN that classifies raw images, for comparison.

## How it works

```
webcam frame ──► MediaPipe Hand Landmarker ──► 21 landmarks (x, y, z)
                                                   │
                     mirror left hands to the training hand
                     subtract the wrist, scale by the largest wrist distance
                                                   │
                                     63 features ──► MLP ──► letter probabilities
                                                                  │
                                     majority vote over the last 10 frames
                                     hold for 1 s ──► append to text
```

**Landmark network:** 63 → 128 → 64 → 28 (A–Z, space, del), with ReLU, batch normalisation and dropout, and 18k parameters. It is trained with class-weighted cross-entropy and Adam for 30 epochs. The "nothing" class is handled by the hand detector: no hand means no prediction.

**CNN baseline:** 3 conv blocks (32/64/128 channels) and two fully connected layers on 64×64 RGB images, 29 classes, trained for 10 epochs in [the notebook](notebooks/ASL_CNN_Training.ipynb).

## Datasets

- **Training:** [ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) (Kaggle). It has 87,000 images at 200×200 px across 29 classes, 3,000 per class, split 70 / 15 / 15 with stratification.
- **Independent evaluation:** [American Sign Language Letters](https://public.roboflow.com/object-detection/american-sign-language-letters) by David Lee (public domain, [Hugging Face mirror](https://huggingface.co/datasets/EitanG98/asl_letters)). It has 720 photos of 26 letters taken by different people in different settings, and none of it was used for training.

## Results

### On the Kaggle test split

| Model | Test accuracy | Notes |
|---|---:|---|
| CNN (images) | 99.84% | 13,050 test images |
| Landmark network | 99.03% (macro F1 0.989) | 9,545 test images where MediaPipe detected a hand (75.8% of the 12,600 test images for the 28 classes) |

These numbers say little about real use. Each Kaggle class is about 3,000 frames of one signer filmed against one background, so a random split places near-identical frames in both training and test.

### Original model on the independent dataset (different people and backgrounds)

| | Result |
|---|---:|
| Hand detected by MediaPipe | 91.5% (659 / 720) |
| Top-1 accuracy on detected hands | **50.4%** |
| Top-3 accuracy on detected hands | 66.0% |
| Top-1 accuracy over all images (no hand = wrong) | 46.1% |

Chance level is about 4%. Letters with a distinctive shape work well: S 97%, K 96%, W 91%, I 90%, B 87%. Letters that differ only in finger or thumb placement are much harder: D, N and T get 0%, X 12%, C 18%. The most common confusions are N→S, X↔D, M→S and H/G→Q. J and Z are motion signs, so a single frame cannot represent them.

![External confusion matrix](results/external_confusion_matrix.png)

Reproduce with `python src/models/evaluate_external.py <folder>` (see below). Per-image results are in [`results/external_eval.csv`](results/external_eval.csv).

### Retrained model: generalising to new signers

[`notebooks/ASL_Landmark_Retraining.ipynb`](notebooks/ASL_Landmark_Retraining.ipynb) retrains the same network. It adds the multi-participant [ASLNow! fingerspelling](https://huggingface.co/datasets/sid220/asl-now-fingerspelling) landmarks (MIT licence) to the Kaggle data and applies landmark augmentation: random mirroring, ±20° rotation, depth scaling and jitter. Kaggle validation frames come from a separate block of each video, which limits near-duplicate leakage. Every setup is scored on the independent photo set above, which is never used for training or model selection.

<!-- RETRAIN:START -->
Independent test set: 720 photos, hand detected in 91.5%. Mean ± std over 3 seeds.

| Training setup | Top-1 | Top-3 | Top-1 over all photos |
|---|---:|---:|---:|
| Kaggle only, no augmentation (original recipe) | 52.5 ± 0.1 | 67.8 ± 0.8 | 48.0 |
| Kaggle only + augmentation | 59.0 ± 0.3 | 74.9 ± 0.8 | 54.0 |
| ASLNow! only + augmentation | 64.2 ± 1.6 | 85.6 ± 0.6 | 58.7 |
| **Kaggle + ASLNow! + augmentation (deployed)** | 73.5 ± 1.4 | 89.0 ± 0.7 | 67.3 |

The deployed model (seed 2) scores **74.4% top-1** and **88.6% top-3** on detected hands.
<!-- RETRAIN:END -->

The original Kaggle-only model is kept as `models/asl_landmark_kaggle_only.pth`.

### Browser and Python give the same predictions

On 78 images, the browser demo and the Python pipeline agree on hand detection for 77, and get the same top-1 accuracy (37 vs 36 correct). The model was trained on features from MediaPipe's older `mp.solutions.hands` API. The current Tasks API, used here and in the browser, gives the same accuracy on the independent set (48.8% vs 48.4% without hand mirroring).

## Project structure

```text
sign-language-interpreter/
├── docs/                      browser demo (GitHub Pages)
│   ├── index.html
│   └── landmark_model.json    exported network weights
├── deploy/
│   └── export_web_model.py    exports models/asl_landmark_best.pth for the browser
├── models/
│   ├── asl_landmark_best.pth  landmark network (deployed)
│   └── asl_cnn_best.pth       CNN
├── notebooks/
│   ├── ASL_CNN_Training.ipynb       CNN training on Colab
│   └── ASL_Landmark_Retraining.ipynb landmark model retraining and evaluation
├── results/                   evaluation outputs and figures
├── src/
│   ├── data/                  dataset exploration, splits, landmark extraction
│   ├── features/              MediaPipe landmark extraction and normalisation (landmarks.py)
│   ├── inference/             webcam interpreter and image prediction scripts
│   └── models/                model definitions, training, evaluation
├── requirements.txt
└── README.md
```

## Setup

Requires Python 3.9–3.12 (the versions MediaPipe provides wheels for).

```bash
git clone https://github.com/Uttra21/sign-language-interpreter.git
cd sign-language-interpreter
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The MediaPipe hand model (`models/hand_landmarker.task`, 7.8 MB) downloads automatically on first run.

### Webcam interpreter

```bash
python src/inference/landmark_webcam.py            # --camera 1 for another camera
```

Hold a sign steady for about a second to add it to the text line. Press **C** to clear and **Q** to quit.

### Evaluate on the independent dataset

```bash
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('EitanG98/asl_letters', repo_type='dataset', local_dir='data/external', allow_patterns='train_val/*')"
python src/models/evaluate_external.py data/external/train_val
```

### Retrain the landmark network

1. Download the Kaggle dataset into `data/raw/`.
2. Run `python src/data/create_splits.py`.
3. Run `python src/data/extract_landmarks.py`.
4. Run `python src/models/train_landmark_model.py` and then `python src/models/test_landmark_model.py`.

After retraining, run `python deploy/export_web_model.py` to update the browser demo.

## Deployment

The demo in `docs/` is a static page served by GitHub Pages (**Settings → Pages → Deploy from a branch → `main` / `docs`**). It loads MediaPipe Tasks Vision from jsDelivr and the hand model from Google's model storage. The 214 kB `landmark_model.json` holds the trained network, which runs as a few lines of JavaScript with no ML runtime.

## Limitations and future work

- **Generalisation:** training on a single signer and background limits accuracy on new people. Training on several datasets (or the independent set with a held-out split) and augmenting the landmarks with rotation, scale and noise are the most direct improvements.
- **Similar hand shapes:** M, N, S, T, A, D and X differ mainly in thumb and finger positions that the landmark coordinates capture weakly. Joint-angle features or a small image crop alongside the landmarks may help.
- **Motion letters:** J and Z need a sequence model over several frames.
- **Fingerspelling only:** full sign language includes motion, facial expression and grammar beyond the alphabet.

## Author

**Uttra Manhas**, B.Tech in Computer Science and Engineering. GitHub: [@Uttra21](https://github.com/Uttra21)

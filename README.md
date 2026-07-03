# Spot the Fake Photo

Tells apart a REAL photo from a PHOTO OF A SCREEN / recapture, using:

1. **21 hand-crafted CV/frequency features** (`features.py`) — FFT moiré,
   DCT double-compression, noise residual, LBP texture, glare, saturation,
   color cast, edges, sharpness. No training data needed to design these;
   they're physics-motivated.
2. **Optionally**, a **frozen pretrained CNN embedding** (`embedding.py`)
   — MobileNetV3-Small (ImageNet weights, no fine-tuning), penultimate
   576-dim feature, PCA-reduced to ~20-30 dims, concatenated onto the 21
   hand-crafted features. Added because the hand-crafted features alone
   plateaued around ~80% honest CV accuracy on the 696-image dataset
   (see `diagnose.py` output) — general-purpose CNN texture/frequency
   statistics pick up some of what the 21 hand-picked signals miss.

`train.py` tries `LogisticRegression` / `RandomForestClassifier` /
`GradientBoostingClassifier`, in both hand-only and hybrid feature modes,
and keeps whichever combination wins on honest 5-fold cross-validation.

## Setup

```bash
pip install -r requirements.txt
```

If you only want the hand-crafted-feature model (no CNN embedding), you
can skip `torch`/`torchvision` and always pass `--no_embedding` to
`train.py`. Everything else works the same either way.

## 1. Collect your data

```
data/
  real/      <- photos of real things
  screen/    <- photos of a screen/printout showing a picture
```

Run `python flag_suspect_real.py --data_dir data` first to catch
WhatsApp-forwarded / downloaded / screenshot images that snuck into
`real/` — they carry compression artifacts that overlap with genuine
recapture signal and will teach the model the wrong thing.

## 2. Train

```bash
python train.py --data_dir data --out model.json
```

This:
- extracts the 21 hand-crafted features for every image,
- extracts CNN embeddings too (cached to `data/.embedding_cache.npz` so
  re-runs while tuning don't repay the CNN forward-pass cost),
- runs **honest cross-validated** accuracy for both hand-only and hybrid
  feature sets, across all 3 candidate models,
- picks whichever combination wins, refits it on all your data, and
  saves `model.json` (linear model) or `model.pkl` + `model.json` sidecar
  (tree ensemble).

Useful flags:
```bash
python train.py --data_dir data --no_embedding          # hand-crafted only, for comparison
python train.py --data_dir data --pca_dims 30            # more embedding dims
python train.py --data_dir data --model gradient_boosting  # skip the auto-comparison
```

Report the printed **honest CV accuracy** number, not the training-set
number (always optimistic) and not `eval.py`'s full-dataset number
(also optimistic — that's data the model has already seen).

## 3. Predict

```bash
python predict.py path/to/image.jpg
# -> 0.93   (0 = real, 1 = screen/recapture)

python predict.py path/to/image.jpg --verbose   # feature values + timing breakdown
```

`predict.py` checks `model.json`'s `feature_mode` field and only invokes
the CNN embedding step if the winning model actually used one — a
hand-only model needs no torch import at all.

## 4. Evaluate (accuracy, latency, threshold sweep)

```bash
python eval.py --data_dir data --model model.json
```

## Files

| File | Purpose |
|---|---|
| `features.py` | 21 hand-crafted CV/frequency features (FFT moiré, DCT, noise, LBP, glare, saturation, color cast, edges, sharpness) |
| `embedding.py` | Frozen pretrained MobileNetV3-Small feature extractor + numpy PCA fit/transform |
| `train.py` | Builds hand-only and hybrid feature sets, honest CV across 3 model types, saves the winner |
| `predict.py` | The required one-line predictor; auto-detects hand-only vs hybrid from `model.json` |
| `eval.py` | Accuracy, confusion matrix, ROC-AUC, threshold sweep, latency benchmark |
| `diagnose.py` | Per-hand-crafted-feature Cohen's d separation + misclassified image list |
| `flag_suspect_real.py` | Flags WhatsApp-forwarded/downloaded images in `real/` by filename pattern |
| `NOTE.md` | Write-up for the submission (approach, accuracy, latency, cost, trade-offs) |

## Why a frozen CNN embedding, not fine-tuning

696 images is not enough to fine-tune a CNN's millions of parameters
without overfitting badly, and the brief rewards small/fast/cheap. Using
MobileNetV3-Small purely as a fixed feature extractor (no gradient
updates) adds general-purpose texture/frequency signal cheaply, without
the data-hunger or training-time cost of fine-tuning. The trade-off is
a heavier dependency (torch/torchvision) and one CNN forward pass per
image at inference — worth it only if it actually moves the honest CV
number; `train.py` prints both hand-only and hybrid numbers side by side
so you can see whether it did on your data.
"""
embedding.py — a frozen, pretrained CNN used purely as a feature extractor
(no fine-tuning), whose output gets PCA-reduced and concatenated onto the
21 hand-crafted features in features.py.

Why add this on top of a plateaued 79.5% CV hand-crafted-feature model:
  diagnose.py showed the hand-crafted features (FFT moire, DCT, noise, LBP,
  glare/color/edges) have only moderate separation (Cohen's d ~0.5-0.6 on
  the strongest ones) and that some real/screen confusion comes from
  images where the *specific* physics cues we hand-picked overlap (e.g.
  WhatsApp-recompressed real photos vs. genuine recaptures). A generic
  ImageNet-pretrained backbone was never trained for this task, but its
  intermediate features still encode broad texture/frequency/color
  statistics that can pick up regularities our 21 hand-picked signals
  don't explicitly encode — cheaply, since we're not training it.

Model: MobileNetV3-Small (torchvision, ImageNet1K weights), frozen.
  - Chosen over ResNet/EfficientNet because it's the smallest widely-used
    ImageNet backbone with good weights (~2.5M params, ~60MB unquantized),
    which matters for the "low latency, low cost, portable to a phone"
    requirement — MobileNetV3 was literally designed for phone inference.
  - We take the 576-dim pooled feature (output of `features` + global
    average pool, i.e. right before the classifier head) as the raw
    embedding — this is the standard "use a pretrained net as a fixed
    feature extractor" recipe.

No fine-tuning: with only 696 images, fine-tuning millions of CNN
parameters would overfit badly and add real training complexity/time.
Frozen-feature-extractor + PCA + the *same* small classifiers already
in train.py is the appropriate amount of model for this data size.

PCA note on leakage: PCA components are directions of maximum variance
in whatever data you fit them on. If you fit PCA on the full dataset
(train+test together) and then run cross-validation, the "test" fold's
own variance structure leaked into the components used to transform it
— that inflates CV accuracy in a way that's easy to miss. train.py fits
PCA fresh inside each CV fold (train rows only) for the honest CV number,
and only fits one final PCA on all data for the deployed model.
"""

import numpy as np
import cv2

# torch/torchvision are imported lazily (only when embeddings are actually
# requested) so that hand-crafted-feature-only workflows (predict.py without
# --use_embedding, or environments where torch isn't installed) still work.
_TORCH_MODEL = None
_TORCH = None

EMBED_DIM_RAW = 576  # MobileNetV3-Small penultimate pooled-feature dimension
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_INPUT_SIZE = 224


def _load_backbone():
    """Lazy-load MobileNetV3-Small once per process, frozen (eval mode,
    no grad). Cached at module level so train.py's per-image loop and
    predict.py's single-image call both pay the load cost only once."""
    global _TORCH_MODEL, _TORCH
    if _TORCH_MODEL is not None:
        return _TORCH_MODEL, _TORCH

    import torch
    import torchvision.models as tvm
    from torchvision.models import MobileNet_V3_Small_Weights

    torch.set_num_threads(max(1, torch.get_num_threads()))
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = tvm.mobilenet_v3_small(weights=weights)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    _TORCH_MODEL = model
    _TORCH = torch
    return _TORCH_MODEL, _TORCH


def _preprocess(img_bgr):
    """BGR uint8 array -> normalized CHW float32 array, ImageNet stats."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_rgb = cv2.resize(img_rgb, (_INPUT_SIZE, _INPUT_SIZE), interpolation=cv2.INTER_AREA)
    x = img_rgb.astype(np.float32) / 255.0
    x = (x - _IMAGENET_MEAN) / _IMAGENET_STD
    x = np.transpose(x, (2, 0, 1))  # HWC -> CHW
    return x


def raw_embedding(image_path_or_array):
    """Single-image raw 576-dim embedding. Accepts a path or a BGR array
    (mirrors features.extract_features's calling convention)."""
    if isinstance(image_path_or_array, str):
        img = cv2.imread(image_path_or_array)
        if img is None:
            raise ValueError(f"Could not read image: {image_path_or_array}")
    else:
        img = image_path_or_array

    model, torch = _load_backbone()
    x = _preprocess(img)
    tensor = torch.from_numpy(x).unsqueeze(0)  # (1, 3, 224, 224)
    with torch.no_grad():
        feats = model.features(tensor)
        pooled = model.avgpool(feats)
        pooled = torch.flatten(pooled, 1)
    return pooled.numpy()[0].astype(np.float32)  # (576,)


def batch_raw_embeddings(image_paths, batch_size=16, verbose=True):
    """Extracts raw embeddings for a list of image paths in batches (much
    faster than one-at-a-time during training, since the backbone forward
    pass dominates). Returns (N, 576) float32 array in input order."""
    model, torch = _load_backbone()
    out = np.empty((len(image_paths), EMBED_DIM_RAW), dtype=np.float32)

    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start:start + batch_size]
        batch_x = []
        for p in batch_paths:
            img = cv2.imread(p)
            if img is None:
                raise ValueError(f"Could not read image: {p}")
            batch_x.append(_preprocess(img))
        batch_tensor = torch.from_numpy(np.stack(batch_x, axis=0))
        with torch.no_grad():
            feats = model.features(batch_tensor)
            pooled = model.avgpool(feats)
            pooled = torch.flatten(pooled, 1)
        out[start:start + len(batch_paths)] = pooled.numpy().astype(np.float32)
        if verbose:
            done = min(start + batch_size, len(image_paths))
            print(f"  embeddings: {done}/{len(image_paths)}", end="\r")
    if verbose:
        print()
    return out


# ------------------------------------------------------------- PCA (numpy)
#
# We implement PCA fit/transform with plain numpy (rather than storing a
# pickled sklearn PCA object) so the reduction step can be re-applied at
# inference time with just mean/components arrays saved in model.json —
# consistent with predict.py's existing "pure numpy at inference" design
# for the linear-model path. (sklearn.decomposition.PCA is still used to
# *fit* during training, for numerical robustness, but only the resulting
# mean_/components_ arrays get saved.)

def fit_pca(X, n_components):
    """Fits PCA and ALSO returns a per-component std, so the reduced
    embedding can be standardized (mean 0, unit variance) to sit on the
    same scale as the already-standardized hand-crafted features. Without
    this, PC1 (much higher variance than PC2, PC3, ...) would dominate an
    L2-regularized logistic regression's weight budget for no principled
    reason."""
    from sklearn.decomposition import PCA
    pca = PCA(n_components=n_components, random_state=42)
    transformed = pca.fit_transform(X)
    scale = transformed.std(axis=0) + 1e-6
    return (
        pca.mean_.astype(np.float32),
        pca.components_.astype(np.float32),
        scale.astype(np.float32),
    )


def transform_pca(X, pca_mean, pca_components, pca_scale):
    """X: (N, 576) raw embeddings. pca_mean: (576,). pca_components: (k, 576).
    pca_scale: (k,). Returns (N, k), standardized."""
    reduced = (X - pca_mean) @ pca_components.T
    return reduced / pca_scale
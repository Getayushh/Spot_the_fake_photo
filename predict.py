#!/usr/bin/env python3
"""
predict.py — the one-line predictor SalesCode asked for.

Usage:
    python predict.py some_image.jpg
    -> prints a single float in [0, 1]     (0 = real photo, 1 = screen/recapture)

Run with --verbose to see per-feature values and timing breakdown.

Dependencies at inference time depend on what train.py produced:
  - hand-only + logistic regression: only numpy + opencv (no sklearn, no torch).
  - hand-only + tree ensemble: numpy + opencv + scikit-learn (for predict_proba).
  - hybrid (hand + CNN embedding), any model type: numpy + opencv + torch/
    torchvision (for the frozen MobileNetV3-Small forward pass), and
    scikit-learn if the winning model was a tree ensemble.
model.json's "feature_mode" field ("hand_only" or "hybrid") tells you
which dependencies a given trained model actually needs — check it before
assuming torch is required.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

from features import feature_vector, FEATURE_NAMES

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.json")
PKL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl")


def load_model(path=MODEL_PATH):
    """Loads either the lightweight logistic-regression JSON (just floats,
    no sklearn needed at inference) or, if a bigger model won during
    training, the sklearn pickle sitting next to it. Works the same way
    whether the model is hand-only or hybrid (hand + CNN embedding) —
    that's controlled by the "feature_mode" field, not the file format."""
    with open(path, "r") as f:
        meta = json.load(f)

    if meta.get("model_type", "logistic_regression") == "logistic_regression" and "coef" in meta:
        meta["_kind"] = "linear"
        return meta

    # ensemble model: load the real weights from the .pkl sidecar
    import joblib

    pkl_path = os.path.join(os.path.dirname(os.path.abspath(path)), "model.pkl")
    bundle = joblib.load(pkl_path)
    bundle["_kind"] = "sklearn"
    return bundle


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _build_feature_vector(image_path, model):
    """Returns (standardized combined feature vector, raw hand-crafted
    feats dict) for one image, matching whatever feature_mode `model` was
    trained with."""
    vec, feats = feature_vector(image_path)  # 21-dim hand-crafted, raw
    mean = np.array(model["mean"], dtype=np.float32)
    std = np.array(model["std"], dtype=np.float32)
    x_hand = (vec - mean) / std

    feature_mode = model.get("feature_mode", "hand_only")  # old model.json files predate this field
    if feature_mode != "hybrid":
        return x_hand, feats

    import embedding as emb

    raw_emb = emb.raw_embedding(image_path)  # (576,)
    pca_mean = np.array(model["pca_mean"], dtype=np.float32)
    pca_components = np.array(model["pca_components"], dtype=np.float32)
    pca_scale = np.array(model["pca_scale"], dtype=np.float32)
    x_emb = emb.transform_pca(raw_emb[None, :], pca_mean, pca_components, pca_scale)[0]

    return np.concatenate([x_hand, x_emb]), feats


def predict(image_path, model=None, verbose=False):
    t0 = time.perf_counter()

    if model is None:
        model = load_model()

    x, feats = _build_feature_vector(image_path, model)
    t_features = time.perf_counter()

    if model.get("_kind") == "sklearn":
        clf = model["clf"]
        # probability of class 1 ("screen")
        score = float(clf.predict_proba(x.reshape(1, -1))[0, 1])
    else:
        coef = np.array(model["coef"], dtype=np.float32)
        intercept = float(model["intercept"])
        score = float(sigmoid(np.dot(x, coef) + intercept))

    t_end = time.perf_counter()

    if verbose:
        print("Hand-crafted feature values:")
        for name, val in feats.items():
            print(f"  {name:28s} {val: .5f}")
        print(f"\nFeature mode: {model.get('feature_mode', 'hand_only')}")
        print(f"Feature extraction (+embedding if hybrid): {(t_features - t0) * 1000:.2f} ms")
        print(f"Model inference:    {(t_end - t_features) * 1000:.2f} ms")
        print(f"Total:              {(t_end - t0) * 1000:.2f} ms")

    return score, (t_end - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="path to image file")
    ap.add_argument("--verbose", action="store_true", help="print feature values + timing")
    ap.add_argument("--model", default=MODEL_PATH, help="path to model.json")
    args = ap.parse_args()

    if not os.path.exists(args.model):
        sys.exit(
            f"model.json not found at {args.model}. Run train.py first:\n"
            f"  python train.py --data_dir data --out model.json"
        )

    model = load_model(args.model)
    score, elapsed = predict(args.image, model=model, verbose=args.verbose)
    print(f"{score:.4f}")


if __name__ == "__main__":
    main()
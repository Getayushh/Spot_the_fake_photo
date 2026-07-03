"""
train.py — trains a small classifier on top of the 21 hand-crafted
features in features.py, optionally concatenated with a PCA-reduced
pretrained-CNN embedding (embedding.py), using your data/real/ and
data/screen/ folders.

Usage:
    python train.py --data_dir data --out model.json
    python train.py --data_dir data --out model.json --no_embedding   # hand-crafted only, for comparison
    python train.py --data_dir data --out model.json --pca_dims 30

Why a frozen pretrained CNN embedding instead of fine-tuning one:
  - 696 images is not enough to fine-tune a CNN without overfitting badly.
  - Used as a FIXED feature extractor (no gradient updates), MobileNetV3-
    Small's ImageNet features add general texture/frequency/color signal
    that diagnose.py showed the 21 hand-crafted features alone were
    missing (~80% CV plateau).
  - Cost: an extra dependency (torch/torchvision, ~200-300MB installed)
    and one CNN forward pass per image at inference (a few ms on CPU).
    This is noted as an explicit trade-off in NOTE.md.

Why the honest CV loop is a manual StratifiedKFold loop (not
cross_val_predict) once embeddings are involved: PCA is a FIT step, and
fitting it on the whole dataset before cross-validating would leak test-
fold variance into the components used to transform that same test fold.
So for the embedding path, PCA is fit fresh inside each training fold.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from features import feature_vector, FEATURE_NAMES

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def load_folder(folder):
    paths = []
    for ext in IMG_EXTS:
        paths.extend(glob.glob(os.path.join(folder, f"*{ext}")))
        paths.extend(glob.glob(os.path.join(folder, f"*{ext.upper()}")))
    return sorted(paths)


def build_dataset(data_dir):
    real_paths = load_folder(os.path.join(data_dir, "real"))
    screen_paths = load_folder(os.path.join(data_dir, "screen"))

    if len(real_paths) == 0 or len(screen_paths) == 0:
        sys.exit(
            f"Need images in {data_dir}/real/ and {data_dir}/screen/. "
            f"Found {len(real_paths)} real, {len(screen_paths)} screen."
        )

    X, y, paths = [], [], []
    for p in real_paths:
        try:
            vec, _ = feature_vector(p)
        except Exception as e:
            print(f"  skip {p}: {e}")
            continue
        X.append(vec)
        y.append(0)  # 0 = real
        paths.append(p)

    for p in screen_paths:
        try:
            vec, _ = feature_vector(p)
        except Exception as e:
            print(f"  skip {p}: {e}")
            continue
        X.append(vec)
        y.append(1)  # 1 = screen / recapture
        paths.append(p)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32), paths


def get_raw_embeddings(paths, data_dir, cache=True):
    """Computes (or loads a cached) (N, 576) raw CNN embedding matrix for
    `paths`, in order. Caching matters here: the CNN forward pass is by
    far the slowest part of training, and you'll re-run train.py many
    times while tuning pca_dims / model choice on the SAME image set."""
    import embedding as emb

    cache_path = os.path.join(data_dir, ".embedding_cache.npz")
    if cache and os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        if list(cached["paths"]) == list(paths):
            print(f"Loaded cached embeddings from {cache_path}")
            return cached["embeddings"]
        else:
            print("Embedding cache is stale (image list changed) — recomputing.")

    print(f"Extracting CNN embeddings for {len(paths)} images (MobileNetV3-Small, frozen)...")
    raw = emb.batch_raw_embeddings(paths)
    if cache:
        np.savez(cache_path, paths=np.array(paths, dtype=object), embeddings=raw)
    return raw


CANDIDATE_MODELS = {
    "logistic_regression": lambda: LogisticRegression(max_iter=2000, C=0.3),
    "random_forest": lambda: RandomForestClassifier(
        n_estimators=150, max_depth=4, min_samples_leaf=8, min_samples_split=16,
        max_features="sqrt", random_state=42, n_jobs=-1
    ),
    "gradient_boosting": lambda: GradientBoostingClassifier(
        n_estimators=80, max_depth=2, learning_rate=0.05, subsample=0.7,
        min_samples_leaf=8, random_state=42
    ),
}


def cross_validate_hand_only(Xs, y, factory, n_splits):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    clf = factory()
    y_pred = cross_val_predict(clf, Xs, y, cv=skf)
    return accuracy_score(y, y_pred), y_pred


def cross_validate_hybrid(hand_Xs, raw_emb, y, factory, n_splits, pca_dims):
    """Manual CV loop: PCA is fit on the TRAIN fold's raw embeddings only,
    then applied to both train and test folds, before concatenating with
    the (already globally standardized) hand-crafted features and fitting
    the classifier. Avoids PCA-leakage inflating the CV number."""
    import embedding as emb

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_pred = np.zeros_like(y)

    for train_idx, test_idx in skf.split(hand_Xs, y):
        pca_mean, pca_components, pca_scale = emb.fit_pca(raw_emb[train_idx], n_components=pca_dims)
        emb_train = emb.transform_pca(raw_emb[train_idx], pca_mean, pca_components, pca_scale)
        emb_test = emb.transform_pca(raw_emb[test_idx], pca_mean, pca_components, pca_scale)

        X_train = np.hstack([hand_Xs[train_idx], emb_train])
        X_test = np.hstack([hand_Xs[test_idx], emb_test])

        clf = factory()
        clf.fit(X_train, y[train_idx])
        y_pred[test_idx] = clf.predict(X_test)

    return accuracy_score(y, y_pred), y_pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data", help="folder containing real/ and screen/")
    ap.add_argument("--out", default="model.json")
    ap.add_argument("--folds", type=int, default=5, help="cross-validation folds for honest accuracy")
    ap.add_argument(
        "--model",
        choices=list(CANDIDATE_MODELS.keys()) + ["auto"],
        default="auto",
        help="which model to train; 'auto' tries all and keeps the best by honest CV accuracy",
    )
    ap.add_argument(
        "--no_embedding", action="store_true",
        help="disable the pretrained-CNN embedding; use only the 21 hand-crafted features",
    )
    ap.add_argument(
        "--pca_dims", type=int, default=24,
        help="PCA-reduced dimensionality of the 576-dim CNN embedding before concatenation",
    )
    ap.add_argument(
        "--no_cache", action="store_true",
        help="recompute CNN embeddings even if a cache file exists",
    )
    ap.add_argument(
        "--logreg_C", type=float, default=0.3,
        help="inverse regularization strength for logistic_regression (use sweep.py to tune this)",
    )
    args = ap.parse_args()
    use_embedding = not args.no_embedding

    CANDIDATE_MODELS["logistic_regression"] = lambda: LogisticRegression(max_iter=3000, C=args.logreg_C)

    print(f"Loading images from {args.data_dir}/real and {args.data_dir}/screen ...")
    X, y, paths = build_dataset(args.data_dir)
    print(f"Loaded {len(y)} images ({(y == 0).sum()} real, {(y == 1).sum()} screen).")

    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-6
    Xs = (X - mean) / std

    n_splits = min(args.folds, min(np.bincount(y)))
    n_splits = max(n_splits, 2)

    candidates = CANDIDATE_MODELS if args.model == "auto" else {args.model: CANDIDATE_MODELS[args.model]}

    raw_emb = None
    if use_embedding:
        raw_emb = get_raw_embeddings(paths, args.data_dir, cache=not args.no_cache)

    # --- baseline: hand-crafted features only (always run, for comparison) ---
    print("\n" + "=" * 70)
    print("BASELINE: 21 hand-crafted features only")
    print("=" * 70)
    hand_results = {}
    for name, factory in candidates.items():
        cv_acc, y_pred_cv = cross_validate_hand_only(Xs, y, factory, n_splits)
        hand_results[name] = (cv_acc, y_pred_cv)
        print(f"  {name:20s} honest {n_splits}-fold CV accuracy = {cv_acc*100:.1f}%")

    results = dict(hand_results)
    feature_mode = "hand_only"
    pca_mean = pca_components = None

    if use_embedding:
        print("\n" + "=" * 70)
        print(f"HYBRID: 21 hand-crafted features + {args.pca_dims}-dim CNN embedding (MobileNetV3-Small)")
        print("=" * 70)
        hybrid_results = {}
        for name, factory in candidates.items():
            cv_acc, y_pred_cv = cross_validate_hybrid(Xs, raw_emb, y, factory, n_splits, args.pca_dims)
            hybrid_results[name] = (cv_acc, y_pred_cv)
            hand_acc = hand_results[name][0]
            delta = (cv_acc - hand_acc) * 100
            print(f"  {name:20s} honest {n_splits}-fold CV accuracy = {cv_acc*100:.1f}%  "
                  f"({'+' if delta >= 0 else ''}{delta:.1f} pts vs hand-only)")

        # pick whichever of hand-only / hybrid, across all model types, wins
        best_hybrid_name = max(hybrid_results, key=lambda k: hybrid_results[k][0])
        best_hybrid_acc = hybrid_results[best_hybrid_name][0]
        best_hand_name = max(hand_results, key=lambda k: hand_results[k][0])
        best_hand_acc = hand_results[best_hand_name][0]

        if best_hybrid_acc >= best_hand_acc:
            results = hybrid_results
            feature_mode = "hybrid"
        else:
            print(
                f"\nNote: best hand-only model ({best_hand_name}, {best_hand_acc*100:.1f}%) "
                f"beat best hybrid model ({best_hybrid_name}, {best_hybrid_acc*100:.1f}%) "
                f"on this dataset — falling back to hand-only for the deployed model."
            )
            results = hand_results
            feature_mode = "hand_only"

    best_name = max(results, key=lambda k: results[k][0])
    best_acc, best_pred = results[best_name]
    print(f"\n=== Best overall: {best_name} / {feature_mode} (honest CV accuracy {best_acc*100:.1f}%) ===")
    print("Confusion matrix [rows=true, cols=pred] (order: real, screen):")
    print(confusion_matrix(y, best_pred))
    print(classification_report(y, best_pred, target_names=["real", "screen"]))

    # --- fit the winning model on ALL data for deployment ---
    clf = candidates[best_name]()
    pca_scale = None
    if feature_mode == "hybrid":
        import embedding as emb
        pca_mean, pca_components, pca_scale = emb.fit_pca(raw_emb, n_components=args.pca_dims)
        emb_all = emb.transform_pca(raw_emb, pca_mean, pca_components, pca_scale)
        X_final = np.hstack([Xs, emb_all])
    else:
        X_final = Xs

    clf.fit(X_final, y)
    train_acc = accuracy_score(y, clf.predict(X_final))
    print(f"Training-set accuracy (fit on all data, optimistic, NOT the honest number): {train_acc*100:.1f}%")
    gap = train_acc - best_acc
    if gap > 0.10:
        print(
            f"WARNING: train accuracy is {gap*100:.0f} points above CV accuracy — "
            f"this model is likely overfitting. The {best_acc*100:.1f}% CV number is "
            f"still the honest one to report, but consider more regularization."
        )

    metadata_common = {
        "feature_mode": feature_mode,
        "hand_feature_names": FEATURE_NAMES,
        "cv_accuracy": best_acc,
        "n_train_real": int((y == 0).sum()),
        "n_train_screen": int((y == 1).sum()),
    }
    if feature_mode == "hybrid":
        metadata_common.update({
            "embedding_backbone": "mobilenet_v3_small_imagenet1k",
            "embedding_raw_dim": int(raw_emb.shape[1]),
            "pca_dims": args.pca_dims,
        })

    if best_name == "logistic_regression":
        model = {
            "model_type": "logistic_regression",
            "mean": mean.tolist(),
            "std": std.tolist(),
            "coef": clf.coef_[0].tolist(),
            "intercept": float(clf.intercept_[0]),
            **metadata_common,
        }
        if feature_mode == "hybrid":
            model["pca_mean"] = pca_mean.tolist()
            model["pca_components"] = pca_components.tolist()
            model["pca_scale"] = pca_scale.tolist()
        with open(args.out, "w") as f:
            json.dump(model, f, indent=2)
        print(f"\nSaved model -> {args.out}")
    else:
        # Tree ensembles can't be expressed as a few float weights, so we
        # pickle the fitted sklearn model. predict.py needs scikit-learn
        # (and, if feature_mode == "hybrid", torch/torchvision) installed
        # at inference time in this case (trade-off noted in NOTE.md:
        # heavier dependency, but meaningfully higher accuracy).
        import joblib

        pkl_path = os.path.splitext(args.out)[0] + ".pkl"
        bundle = {
            "model_type": best_name,
            "mean": mean,
            "std": std,
            "clf": clf,
            **metadata_common,
        }
        if feature_mode == "hybrid":
            bundle["pca_mean"] = pca_mean
            bundle["pca_components"] = pca_components
            bundle["pca_scale"] = pca_scale
        joblib.dump(bundle, pkl_path)

        with open(args.out, "w") as f:
            json.dump(
                {
                    **metadata_common,
                    "model_type": best_name,
                    "note": f"Full model weights are in {os.path.basename(pkl_path)} (sklearn pickle), "
                    f"not this file, because {best_name} isn't a small linear model.",
                },
                f,
                indent=2,
            )
        print(f"\nSaved model -> {pkl_path}  (+ metadata sidecar -> {args.out})")


if __name__ == "__main__":
    main()
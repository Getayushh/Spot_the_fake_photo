"""
sweep.py — grid search over pca_dims x logistic-regression C for the
hybrid (hand-crafted + CNN embedding) model, reusing the cached CNN
embeddings from a previous train.py run (data/.embedding_cache.npz) so
this doesn't re-pay the CNN forward-pass cost.

Why this instead of guessing one combination at a time: the first hybrid
run used pca_dims=24 and C=0.3 as starting guesses, neither tuned. The
train/CV gap (85.1% vs 82.5%) was small, suggesting under- rather than
over-fitting — i.e. C=0.3 may be regularizing away real signal. This
sweeps both knobs properly.

Usage:
    python sweep.py --data_dir data
"""

import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

from train import build_dataset, get_raw_embeddings
import embedding as emb


def cross_validate(hand_Xs, raw_emb, y, n_splits, pca_dims, C):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_pred = np.zeros_like(y)
    for train_idx, test_idx in skf.split(hand_Xs, y):
        pca_mean, pca_components, pca_scale = emb.fit_pca(raw_emb[train_idx], n_components=pca_dims)
        emb_train = emb.transform_pca(raw_emb[train_idx], pca_mean, pca_components, pca_scale)
        emb_test = emb.transform_pca(raw_emb[test_idx], pca_mean, pca_components, pca_scale)

        X_train = np.hstack([hand_Xs[train_idx], emb_train])
        X_test = np.hstack([hand_Xs[test_idx], emb_test])

        clf = LogisticRegression(max_iter=3000, C=C)
        clf.fit(X_train, y[train_idx])
        y_pred[test_idx] = clf.predict(X_test)
    return accuracy_score(y, y_pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--pca_dims_grid", type=int, nargs="+", default=[8, 16, 24, 32, 48, 64, 96])
    ap.add_argument("--C_grid", type=float, nargs="+", default=[0.05, 0.1, 0.3, 1.0, 3.0, 10.0])
    args = ap.parse_args()

    X, y, paths = build_dataset(args.data_dir)
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-6
    Xs = (X - mean) / std

    raw_emb = get_raw_embeddings(paths, args.data_dir, cache=True)  # uses existing cache, fast
    n_splits = min(args.folds, min(np.bincount(y)))

    print(f"Sweeping {len(args.pca_dims_grid)} pca_dims x {len(args.C_grid)} C values "
          f"({len(args.pca_dims_grid) * len(args.C_grid)} combos, {n_splits}-fold CV each)...\n")

    results = []
    for pca_dims in args.pca_dims_grid:
        row = []
        for C in args.C_grid:
            acc = cross_validate(Xs, raw_emb, y, n_splits, pca_dims, C)
            row.append(acc)
        results.append(row)
        row_str = "  ".join(f"{a*100:5.1f}%" for a in row)
        print(f"pca_dims={pca_dims:3d}  " + row_str)

    results = np.array(results)
    best_i, best_j = np.unravel_index(results.argmax(), results.shape)
    best_pca = args.pca_dims_grid[best_i]
    best_C = args.C_grid[best_j]
    best_acc = results[best_i, best_j]

    print(f"\nColumn headers (C): {args.C_grid}")
    print(f"\nBEST: pca_dims={best_pca}  C={best_C}  honest {n_splits}-fold CV accuracy = {best_acc*100:.1f}%")
    print(f"\nTo train the final model with these settings:")
    print(f"  (edit CANDIDATE_MODELS['logistic_regression'] in train.py to use C={best_C},")
    print(f"   then run: python train.py --data_dir data --out model.json --pca_dims {best_pca})")


if __name__ == "__main__":
    main()
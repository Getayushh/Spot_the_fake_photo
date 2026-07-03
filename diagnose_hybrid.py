"""
diagnose_hybrid.py — like diagnose.py, but for the hybrid (hand-crafted +
CNN embedding) feature set instead of hand-crafted-only. Reuses cached
embeddings from a previous train.py run.

1. Prints per-PCA-dimension separation (Cohen's d) so you can see whether
   the embedding dims are actually carrying signal beyond what the 21
   hand-crafted features already had.
2. Prints misclassified images from the SAME model/settings that
   train.py picked (logistic_regression, hybrid, whatever pca_dims/C you
   pass) so you can compare this list against the hand-only model's
   misclassified list and see whether it's the same hard images or a
   different failure pattern.
3. Cross-references misclassified "real" images against
   flag_suspect_real.py's WhatsApp/hash/screenshot filename patterns, to
   check whether the known overlap case (WhatsApp-recompressed real
   photos) explains a meaningful chunk of the remaining errors, or
   whether something else is now the dominant failure mode.

Usage:
    python diagnose_hybrid.py --data_dir data --pca_dims 24 --logreg_C 1.0
"""

import argparse
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from train import build_dataset, get_raw_embeddings
from flag_suspect_real import classify as flag_classify
import embedding as emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--pca_dims", type=int, default=24)
    ap.add_argument("--logreg_C", type=float, default=1.0)
    ap.add_argument("--show_misclassified", type=int, default=40)
    args = ap.parse_args()

    X, y, paths = build_dataset(args.data_dir)
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-6
    Xs = (X - mean) / std
    raw_emb = get_raw_embeddings(paths, args.data_dir, cache=True)

    n_splits = min(args.folds, min(np.bincount(y)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    y_pred = np.zeros_like(y)
    y_score = np.zeros(len(y), dtype=float)
    # keep one fold's PCA around for the Cohen's d printout below (any
    # fold is representative enough for a diagnostic, not the deployed model)
    last_pca = None

    for train_idx, test_idx in skf.split(Xs, y):
        pca_mean, pca_components, pca_scale = emb.fit_pca(raw_emb[train_idx], n_components=args.pca_dims)
        emb_train = emb.transform_pca(raw_emb[train_idx], pca_mean, pca_components, pca_scale)
        emb_test = emb.transform_pca(raw_emb[test_idx], pca_mean, pca_components, pca_scale)

        X_train = np.hstack([Xs[train_idx], emb_train])
        X_test = np.hstack([Xs[test_idx], emb_test])

        clf = LogisticRegression(max_iter=3000, C=args.logreg_C)
        clf.fit(X_train, y[train_idx])
        y_pred[test_idx] = clf.predict(X_test)
        y_score[test_idx] = clf.predict_proba(X_test)[:, 1]
        last_pca = (pca_mean, pca_components, pca_scale)

    acc = (y_pred == y).mean()
    print(f"Hybrid model (pca_dims={args.pca_dims}, C={args.logreg_C}): "
          f"honest {n_splits}-fold CV accuracy = {acc*100:.1f}%\n")

    # --- Cohen's d on the embedding dims (one representative fold's PCA) ---
    pca_mean, pca_components, pca_scale = last_pca
    emb_reduced = emb.transform_pca(raw_emb, pca_mean, pca_components, pca_scale)
    print("=" * 70)
    print("PER-EMBEDDING-DIM SEPARATION (Cohen's d, one representative fold's PCA)")
    print("=" * 70)
    d_scores = []
    for i in range(emb_reduced.shape[1]):
        real_vals, screen_vals = emb_reduced[y == 0, i], emb_reduced[y == 1, i]
        pooled_std = np.sqrt((real_vals.std() ** 2 + screen_vals.std() ** 2) / 2) + 1e-9
        d = (screen_vals.mean() - real_vals.mean()) / pooled_std
        d_scores.append((f"embed_pc_{i}", d))
    for name, d in sorted(d_scores, key=lambda t: -abs(t[1]))[:15]:
        bar = "#" * int(min(abs(d), 3) * 15)
        print(f"  {name:16s} d={d:+.3f}  {bar}")
    print(f"  ... ({len(d_scores)} embedding dims total; showing top 15 by |d|)")

    # --- misclassified images ---
    print()
    print("=" * 70)
    print("MISCLASSIFIED IMAGES (honest CV predictions, hybrid model)")
    print("=" * 70)
    wrong = np.where(y_pred != y)[0]
    print(f"{len(wrong)} / {len(y)} misclassified ({len(wrong)/len(y)*100:.1f}%)\n")

    label_name = {0: "real", 1: "screen"}
    flagged_wrong_real = 0
    for idx in wrong[: args.show_misclassified]:
        note = ""
        if y[idx] == 0:  # true label is real
            reasons = flag_classify(os.path.basename(paths[idx]))
            if reasons:
                note = f"  <-- {'; '.join(reasons)}"
                flagged_wrong_real += 1
        print(f"  TRUE={label_name[y[idx]]:6s} PRED={label_name[y_pred[idx]]:6s} "
              f"score={y_score[idx]:.2f}  {paths[idx]}{note}")
    if len(wrong) > args.show_misclassified:
        print(f"  ... and {len(wrong) - args.show_misclassified} more")

    n_wrong_real = int((y[wrong] == 0).sum())
    print(f"\nOf {len(wrong)} total misclassifications, {n_wrong_real} are true-'real' images "
          f"misclassified as 'screen'.")
    if n_wrong_real:
        print(f"Of those, {flagged_wrong_real} (in the shown subset) match a WhatsApp/hash/"
              f"screenshot filename pattern — i.e. the known compression-artifact-overlap case.")
        print("If that fraction is high, the remaining ceiling is largely the known real-feature")
        print("overlap limitation, not a fixable modeling gap. If it's low, something else is")
        print("now the dominant failure mode — eyeball the un-flagged misclassified images above.")


if __name__ == "__main__":
    main()
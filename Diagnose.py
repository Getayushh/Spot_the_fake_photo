"""
diagnose.py — run this before adding more features blindly.

1. Prints per-feature separation (Cohen's d) between real/screen so you can
   see which of your 21 features actually carry signal on YOUR data, and
   which are dead weight (or even hurting via noise).
2. Prints the file paths of misclassified images (from honest CV
   predictions) so you can eyeball them and spot a pattern — e.g. "all
   failures are printouts", "all failures are dim/blurry", "half these
   'screen' labels look mislabeled".

Usage:
    python diagnose.py --data_dir data
"""

import argparse
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.ensemble import GradientBoostingClassifier

from train import build_dataset
from features import FEATURE_NAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--show_misclassified", type=int, default=20)
    args = ap.parse_args()

    X, y, paths = build_dataset(args.data_dir)
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-6
    Xs = (X - mean) / std

    print("=" * 70)
    print("PER-FEATURE SEPARATION (Cohen's d — bigger |d| = more useful)")
    print("=" * 70)
    d_scores = []
    for i, name in enumerate(FEATURE_NAMES):
        real_vals, screen_vals = X[y == 0, i], X[y == 1, i]
        pooled_std = np.sqrt((real_vals.std() ** 2 + screen_vals.std() ** 2) / 2) + 1e-9
        d = (screen_vals.mean() - real_vals.mean()) / pooled_std
        d_scores.append((name, d))
    for name, d in sorted(d_scores, key=lambda t: -abs(t[1])):
        bar = "#" * int(min(abs(d), 3) * 15)
        flag = "  <-- weak, consider dropping" if abs(d) < 0.15 else ""
        print(f"  {name:28s} d={d:+.3f}  {bar}{flag}")

    print()
    print("=" * 70)
    print("MISCLASSIFIED IMAGES (honest cross-validated predictions)")
    print("=" * 70)
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    clf = GradientBoostingClassifier(
        n_estimators=80, max_depth=2, learning_rate=0.05, subsample=0.7,
        min_samples_leaf=8, random_state=42
    )
    y_pred = cross_val_predict(clf, Xs, y, cv=skf)
    wrong = np.where(y_pred != y)[0]
    print(f"{len(wrong)} / {len(y)} misclassified ({len(wrong)/len(y)*100:.1f}%)\n")

    label_name = {0: "real", 1: "screen"}
    for idx in wrong[: args.show_misclassified]:
        print(f"  TRUE={label_name[y[idx]]:6s} PRED={label_name[y_pred[idx]]:6s}  {paths[idx]}")

    if len(wrong) > args.show_misclassified:
        print(f"  ... and {len(wrong) - args.show_misclassified} more")

    print()
    print("Look for a PATTERN in the misclassified list above:")
    print("  - Same folder/session/lighting repeatedly? -> that condition needs more training examples")
    print("  - Screen images that look like they might actually be real (or vice versa)? -> mislabeling")
    print("  - All one screen type (e.g. only printouts, or only one phone model)? -> feature gap for that type")


if __name__ == "__main__":
    main()
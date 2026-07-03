"""
eval.py — measures the two numbers SalesCode explicitly asks for
(latency, and an honest accuracy), plus a threshold sweep so you can
justify your cutoff choice.

Usage:
    python eval.py --data_dir data --model model.json
"""

import argparse

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, precision_recall_curve

from predict import load_model, predict
from train import build_dataset, get_raw_embeddings
from features import feature_vector


def score_batch(model, X, paths, data_dir):
    """Score a whole matrix of raw (unstandardized) hand-crafted feature
    rows at once, adding the CNN-embedding block too if the model is
    hybrid. Mirrors predict.py's per-image logic so eval.py stays
    consistent with whatever predict.py actually does at inference time."""
    mean = np.array(model["mean"])
    std = np.array(model["std"])
    Xs = (X - mean) / std

    feature_mode = model.get("feature_mode", "hand_only")
    if feature_mode == "hybrid":
        import embedding as emb

        raw_emb = get_raw_embeddings(paths, data_dir, cache=True)
        pca_mean = np.array(model["pca_mean"])
        pca_components = np.array(model["pca_components"])
        pca_scale = np.array(model["pca_scale"])
        emb_reduced = emb.transform_pca(raw_emb, pca_mean, pca_components, pca_scale)
        Xs = np.hstack([Xs, emb_reduced])

    if model.get("_kind") == "sklearn":
        return model["clf"].predict_proba(Xs)[:, 1]
    coef = np.array(model["coef"])
    intercept = model["intercept"]
    return 1.0 / (1.0 + np.exp(-(Xs @ coef + intercept)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--model", default="model.json")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--n_latency_runs", type=int, default=30)
    args = ap.parse_args()

    model = load_model(args.model)
    X, y, paths = build_dataset(args.data_dir)

    scores = score_batch(model, X, paths, args.data_dir)
    preds = (scores >= args.threshold).astype(int)

    acc = (preds == y).mean()
    cm = confusion_matrix(y, preds)
    auc = roc_auc_score(y, scores)

    print(f"Feature mode: {model.get('feature_mode', 'hand_only')}")
    print(f"Full-dataset accuracy @ threshold={args.threshold}: {acc*100:.1f}%")
    print("(Note: for the TRUE honest number, use train.py's cross-validated accuracy —")
    print(" this number is measured on data the model has already seen.)")
    print(f"ROC-AUC: {auc:.3f}")
    print("Confusion matrix [rows=true, cols=pred] (order: real, screen):")
    print(cm)

    # threshold sweep to help pick a cutoff
    print("\nThreshold sweep (precision/recall on 'screen' = positive class):")
    precisions, recalls, thresholds = precision_recall_curve(y, scores)
    for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        p = (scores >= t).astype(int)
        tp = ((p == 1) & (y == 1)).sum()
        fp = ((p == 1) & (y == 0)).sum()
        fn = ((p == 0) & (y == 1)).sum()
        tn = ((p == 0) & (y == 0)).sum()
        precision = tp / (tp + fp) if (tp + fp) else float("nan")
        recall = tp / (tp + fn) if (tp + fn) else float("nan")
        false_accuse_rate = fp / (fp + tn) if (fp + tn) else float("nan")
        print(f"  t={t:.1f}  precision={precision:.2f}  recall={recall:.2f}  "
              f"false-accuse-rate={false_accuse_rate:.2f}")

    # latency benchmark — uses predict.py's real per-image path (including
    # the CNN forward pass if the model is hybrid), not the batched
    # score_batch() above, since that's what actually runs in production.
    print(f"\nLatency benchmark ({args.n_latency_runs} runs on {paths[0]}):")
    times = []
    for _ in range(args.n_latency_runs):
        _, elapsed = predict(paths[0], model=model)
        times.append(elapsed * 1000)
    times = np.array(times)
    print(f"  mean={times.mean():.2f} ms  median={np.median(times):.2f} ms  "
          f"p95={np.percentile(times, 95):.2f} ms")


if __name__ == "__main__":
    main()
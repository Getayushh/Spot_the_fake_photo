"""
flag_suspect_real.py — finds images in data/real/ that were likely NOT
taken directly by a camera (WhatsApp-forwarded, downloaded, screenshotted,
etc.) and therefore carry compression artifacts that confuse a recapture
detector even though they're genuinely "real" photos.

This doesn't delete anything — it just lists suspects for you to eyeball
and move out of the training set (or into a separate folder) if you agree
they shouldn't be used to teach "what a real, single-generation photo
looks like."

Usage:
    python flag_suspect_real.py --data_dir data
"""

import argparse
import glob
import os
import re

WA_PATTERN = re.compile(r"-WA\d+\.", re.IGNORECASE)
HASH_PATTERN = re.compile(r"^[0-9a-f]{16,}\.", re.IGNORECASE)  # long hex filename
SCREENSHOT_PATTERN = re.compile(r"screenshot|screen[\s_-]?shot", re.IGNORECASE)


def classify(filename):
    reasons = []
    if WA_PATTERN.search(filename):
        reasons.append("WhatsApp-processed (WA naming convention — recompressed by WhatsApp)")
    if HASH_PATTERN.search(filename):
        reasons.append("hash-style filename — likely downloaded/saved, not camera-native")
    if SCREENSHOT_PATTERN.search(filename):
        reasons.append("looks like a screenshot filename")
    return reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    args = ap.parse_args()

    real_dir = os.path.join(args.data_dir, "real")
    paths = sorted(
        p for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
        for p in glob.glob(os.path.join(real_dir, ext))
    )

    suspects = []
    for p in paths:
        reasons = classify(os.path.basename(p))
        if reasons:
            suspects.append((p, reasons))

    print(f"Scanned {len(paths)} images in {real_dir}")
    print(f"Found {len(suspects)} suspects likely NOT a direct single-generation camera photo:\n")
    for p, reasons in suspects:
        print(f"  {p}")
        for r in reasons:
            print(f"      - {r}")

    print(
        f"\nRecommendation: review these {len(suspects)} manually. If they really are "
        f"WhatsApp-forwarded / downloaded images (not something you shot yourself), "
        f"move them out of data/real/ before retraining — they're likely teaching the "
        f"model the wrong thing."
    )


if __name__ == "__main__":
    main()
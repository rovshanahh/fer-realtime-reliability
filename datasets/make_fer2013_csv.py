"""List the FER2013 images of one split with their labels.

    python datasets/make_fer2013_csv.py --root /path/to/fer2013

The root folder must contain test/angry, test/happy and so on. Files are sorted,
so the output is the same on every machine.
"""
import argparse
import csv
from pathlib import Path

LABEL_MAP = {
    "neutral": 0,
    "happy": 1,
    "sad": 2,
    "surprise": 3,
    "fear": 4,
    "disgust": 5,
    "angry": 6,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="FER2013 folder")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="fer2013_test.csv")
    args = ap.parse_args()

    rows = []
    for emotion, label in LABEL_MAP.items():
        folder = Path(args.root) / args.split / emotion
        if not folder.is_dir():
            raise SystemExit(f"Folder not found: {folder}")
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() in (".jpg", ".png"):
                rows.append((f"{args.split}/{emotion}/{f.name}", label))

    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label"])
        writer.writerows(rows)
    print(f"{len(rows)} images written to {args.out}")


if __name__ == "__main__":
    main()

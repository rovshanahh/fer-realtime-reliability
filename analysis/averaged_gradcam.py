"""Average Grad-CAM over many frames per expression (Table 6, Figure 6).

    python -m analysis.averaged_gradcam \
        --layer4 checkpoints/resnet50_finetuned_best.pt \
        --layer3 checkpoints/resnet50_layer3_finetuned_best.pt \
        --segment neutral=/path/to/P2_S6.mov:0:285 \
        --segment happy=/path/to/P2_S6.mov:315:585 \
        --segment sad=/path/to/P2_S7.mov:315:612 \
        --segment surprise=/path/to/P2_S8.mov:315:602 \
        --step 3

A segment is name=video:first:last, last excluded. --step N uses every Nth
frame. The segments above are examples. Set them and --step to the values used
for the manuscript. No video frame is ever saved, only the averaged maps.
Writes averaged_gradcam.json, averaged_gradcam.npz and averaged_gradcam.pdf.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision import transforms

from config import FERConfig
from detection.haar import HaarCascadeDetector
from interpretability.gradcam import GradCAM
from model.resnet50_fer import ResNet50FER

# Fractions of the face crop height, fixed for every cell.
BANDS = {"upper": (0.18, 0.45), "middle": (0.45, 0.62), "lower": (0.62, 0.92)}
SIZE = 224


def parse_segment(text):
    label, rest = text.split("=", 1)
    path, first, last = rest.rsplit(":", 2)
    return label, path, int(first), int(last)


def face_crops(path, first, last, step, detector):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {path}")
    index = 0
    while index < last:
        ok, frame = cap.read()
        if not ok:
            break
        if index >= first and (index - first) % step == 0:
            box = detector.detect(frame)
            if box is not None:
                h, w = frame.shape[:2]
                x1, y1, x2, y2 = (int(v) for v in box)
                crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                if crop.size:
                    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    yield cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
        index += 1
    cap.release()


def band_shares(mean_map):
    total = mean_map.sum()
    edge = lambda f: int(round(f * mean_map.shape[0]))
    return {k: float(mean_map[edge(a):edge(b)].sum() / total) if total > 0 else 0.0
            for k, (a, b) in BANDS.items()}


def draw(maps, counts, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    depths = list(maps)
    labels = list(maps[depths[0]])
    fig, ax = plt.subplots(len(depths), len(labels), squeeze=False,
                           figsize=(2.4 * len(labels), 2.7 * len(depths)))
    for i, d in enumerate(depths):
        for j, l in enumerate(labels):
            m = maps[d][l]
            ax[i][j].imshow(m / max(m.max(), 1e-12), cmap="Blues", vmin=0, vmax=1)
            for y in (0.45, 0.62):
                ax[i][j].axhline(y * SIZE, ls="--", lw=0.6, color="grey")
            ax[i][j].set(xticks=[], yticks=[], xlabel=f"n = {counts[d][l]}")
            if i == 0:
                ax[i][j].set_title(l.capitalize())
            if j == 0:
                ax[i][j].set_ylabel(d)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layer4", required=True, help="Layer4+FC checkpoint")
    ap.add_argument("--layer3", required=True, help="Layer3+Layer4+FC checkpoint")
    ap.add_argument("--segment", action="append", required=True, help="name=video:first:last")
    ap.add_argument("--step", type=int, default=1, help="use every Nth frame")
    ap.add_argument("--out", default="results/analysis")
    args = ap.parse_args()

    cfg = FERConfig()
    detector = HaarCascadeDetector()
    tfm = transforms.Compose([transforms.ToTensor(),
                              transforms.Normalize(cfg.imagenet_mean, cfg.imagenet_std)])
    crops = {}
    for text in args.segment:
        label, path, first, last = parse_segment(text)
        crops.setdefault(label, []).extend(face_crops(path, first, last, args.step, detector))
        if not crops[label]:
            raise SystemExit(f"No face detected in segment: {text}")

    maps, counts, shares = {}, {}, {}
    for depth, ckpt in (("Layer4+FC", args.layer4), ("Layer3+Layer4+FC", args.layer3)):
        model = ResNet50FER(num_classes=cfg.num_classes, pretrained_imagenet=False)
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model.eval()
        cam = GradCAM(model, model.backbone.layer4[-1])
        maps[depth], counts[depth], shares[depth] = {}, {}, {}
        for label, images in crops.items():
            total = np.zeros((SIZE, SIZE))
            for img in images:
                m = cam.generate(tfm(img).unsqueeze(0))       # gradient of the predicted class
                total += cv2.resize(m, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
            maps[depth][label] = total / len(images)
            counts[depth][label] = len(images)
            shares[depth][label] = band_shares(maps[depth][label])
            print(f"{depth:18} {label:9} n={len(images):4d}  "
                  + "  ".join(f"{k} {v:.3f}" for k, v in shares[depth][label].items()))
        cam.close()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "averaged_gradcam.json").write_text(json.dumps(dict(
        bands=BANDS, step=args.step, frames=counts, shares=shares), indent=2) + "\n")
    np.savez_compressed(out / "averaged_gradcam.npz",
                        **{f"{d}_{l}": m for d in maps for l, m in maps[d].items()})
    draw(maps, counts, out / "averaged_gradcam.pdf")


if __name__ == "__main__":
    main()

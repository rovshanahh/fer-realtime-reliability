#!/usr/bin/env python3
"""Process every scenario video for one participant.

    python run_all.py --videos /path/to/videos --participant P2 --out results_P2

For each video the classifier runs once per frame, and all four temporal modes
(none, ema, voting, hybrid) are derived from the same softmax outputs. The script
computes LFR, MSL, PJ-L1, FDDR, RD and, where scenarios.json defines a transition
frame, frame-level accuracy. It writes per-frame logs, metrics, summary.json and
table.tex.

Voting and Hybrid emit a single label. Computing PJ-L1 from a one-hot label would
give exactly 2 x LFR, so PJ-L1 always comes from the real probability stream.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis.temporal_core import (MARGIN, METHODS, NAME2ID, apply_method, frame_accuracy,
                                    load_scenarios, reaction_delay, scenario_info, summarise,
                                    temporal_metrics, write_table)
from config import FERConfig
from detection.haar import HaarCascadeDetector
from model.resnet50_fer import ResNet50FER


def extract_probs(video, model, detector, cfg, device):
    """Pass over the video once and return the raw softmax vector of every frame."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tfm = transforms.Compose([transforms.ToTensor(),
                              transforms.Normalize(cfg.imagenet_mean, cfg.imagenet_std)])
    probs, detected = [], []
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        box = detector.detect(frame)
        if box is None:
            probs.append(None); detected.append(0)
            continue
        x1, y1, x2, y2 = box
        h, w = frame.shape[:2]
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(x2)), min(h, int(y2))
        if x2 <= x1 or y2 <= y1:
            probs.append(None); detected.append(0)
            continue
        crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        crop = cv2.resize(crop, (cfg.input_size, cfg.input_size), interpolation=cv2.INTER_LINEAR)
        with torch.no_grad():
            p = torch.softmax(model(tfm(crop).unsqueeze(0).to(device)), 1)[0].cpu().numpy()
        probs.append(p.astype(np.float64)); detected.append(1)
    cap.release()
    return probs, detected, len(probs) / max(1e-9, time.time() - t0), fps_src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, help="folder with the videos, named S1.mov, S2.mov, ...")
    ap.add_argument("--weights", default="checkpoints/resnet50_layer3_finetuned_best.pt")
    ap.add_argument("--scenarios", default="scenarios.json", help="scenario definitions")
    ap.add_argument("--participant", default="P1")
    ap.add_argument("--out", default="results_new")
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--margin", type=int, default=MARGIN,
                    help="frames excluded on each side of the transition, 15 removes 30 in total")
    args = ap.parse_args()

    cfg = FERConfig()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device}\n")

    meta = {}
    if Path(args.scenarios).exists():
        meta = load_scenarios(args.scenarios)
        print(f"Scenario definitions read from {args.scenarios}\n")
    else:
        print(f"WARNING: {args.scenarios} not found. Frame accuracy and RD will not be computed.\n")

    model = ResNet50FER(num_classes=cfg.num_classes, pretrained_imagenet=False)
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.to(device).eval()
    detector = HaarCascadeDetector()

    out = Path(args.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "metrics").mkdir(exist_ok=True)

    vids = sorted(p for p in Path(args.videos).iterdir()
                  if p.suffix.lower() in (".mov", ".mp4", ".avi", ".m4v") and not p.name.startswith("."))
    if not vids:
        sys.exit(f"ERROR: no videos found in {args.videos}")
    print(f"{len(vids)} videos found\n" + "=" * 100)

    rows = []
    for v in vids:
        scen = v.stem.split("_")[0].upper()
        info = scenario_info(meta, args.participant, scen)
        cf = info.get("change_frame")
        src = NAME2ID.get(info.get("source_label", ""))
        tgt = NAME2ID.get(info.get("target_label", ""))

        print(f"\n[{scen}] {v.name}  running the model", flush=True)
        probs, det, fps, srcfps = extract_probs(v, model, detector, cfg, device)
        print(f"  {len(probs)} frames, source {srcfps:.1f} FPS, processing {fps:.1f} FPS")

        for m in METHODS:
            labels, stream, conf = apply_method(probs, m, args.alpha, args.window)
            lfr, msl, pj, fddr = temporal_metrics(labels, stream, det)
            rd = reaction_delay(labels, cf, tgt)
            acc, pre, post, n = frame_accuracy(labels, cf, src, tgt, args.margin)
            seen = [c for c in conf if c > 0]
            r = dict(participant=args.participant, scenario=scen, method=m,
                     frames=len(probs), LFR=lfr, MSL=msl, PJ_L1=pj, FDDR=fddr,
                     RD_frames=rd, frame_acc=acc, pre_acc=pre, post_acc=post,
                     n_scored=n, mean_conf=float(np.mean(seen)) if seen else 0.0,
                     avg_FPS=fps, change_frame=cf,
                     source=info.get("source_label"), target=info.get("target_label"))
            if lfr is None:
                print(f"    {m:7} skipped, fewer than two frames with a detected face")
                continue
            rows.append(r)
            name = f"{args.participant}_{scen}_{m}"
            (out / "metrics" / f"{name}.json").write_text(json.dumps(r, indent=2) + "\n")
            with (out / "logs" / f"{name}.csv").open("w") as f:
                f.write("frame,face_detected,label,confidence," + ",".join(f"p{i}" for i in range(8)) + "\n")
                for i, (l, s, c, d) in enumerate(zip(labels, stream, conf, det)):
                    pv = ",".join(f"{x:.8f}" for x in (s if s is not None else np.zeros(8)))
                    f.write(f"{i},{d},{l},{c:.6f},{pv}\n")
            fa = f"{acc:.4f}" if acc is not None else "-"
            print(f"    {m:7} LFR={lfr:.4f}  MSL={msl:7.2f}  PJ={pj:.4f}  FDDR={fddr:.4f}"
                  f"  RD={str(rd):>5}  frame-acc={fa}")

    if not rows:
        sys.exit("ERROR: no face was detected in any video")

    summary = summarise(rows)
    print("\n" + "=" * 100 + "\nSUMMARY  (mean over scenarios)\n" + "=" * 100)
    print(f"{'Method':<9}{'LFR':>9}{'MSL':>9}{'PJ-L1':>9}{'FDDR':>9}{'frame-acc':>11}")
    for m, s in summary.items():
        a = f"{s['frame_acc']:.4f}" if s["frame_acc"] is not None else "-"
        print(f"{m:<9}{s['LFR']:>9.4f}{s['MSL']:>9.2f}{s['PJ_L1']:>9.4f}{s['FDDR']:>9.4f}{a:>11}")

    base = summary["none"]
    if base["LFR"] and base["PJ_L1"]:
        print("\nImprovement over raw inference")
        for m in ("ema", "voting", "hybrid"):
            s = summary[m]
            print(f"  {m:7} LFR -{100 * (1 - s['LFR'] / base['LFR']):.2f}%   "
                  f"MSL x{s['MSL'] / base['MSL']:.2f}   PJ-L1 -{100 * (1 - s['PJ_L1'] / base['PJ_L1']):.2f}%")

    (out / "summary.json").write_text(json.dumps(dict(rows=rows, summary=summary), indent=2) + "\n")
    write_table(rows, out / "table.tex")
    print(f"\nWritten to {out}/")


if __name__ == "__main__":
    main()

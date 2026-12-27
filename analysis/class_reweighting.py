"""Reweight AffectNet validation to the live class mix (Table 38).

    python -m analysis.class_reweighting

Uses the saved offline logits, so no images or model are needed. Writes
results/analysis/class_reweighting.json.
"""
import json

import numpy as np

from analysis.live_calibration import scored_frames
from analysis.temporal_core import CLASSES, ROOT, labelled_sequences, scored_mask


def row(accuracy, confidence):
    return dict(accuracy=float(accuracy), mean_confidence=float(confidence),
                gap=float(confidence - accuracy))


def main():
    seqs = labelled_sequences()
    reference = np.concatenate([s.reference[scored_mask(s.detected, s.change)] for s in seqs])
    mix = np.bincount(reference, minlength=8) / len(reference)

    z = np.load(ROOT / "results/calibration/layer3_affectnet_calibration_predictions.npz")
    logits, labels = z["logits"].astype(float), z["labels"]
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    correct, conf = p.argmax(axis=1) == labels, p.max(axis=1)

    weight = (mix / np.bincount(labels, minlength=8))[labels]
    live_ok, live_conf = map(np.concatenate, scored_frames(seqs, ("none", 1.0, 1)))
    result = dict(live_class_mix=dict(zip(CLASSES, mix.tolist())),
                  affectnet_native=row(correct.mean(), conf.mean()),
                  affectnet_reweighted=row((weight * correct).sum(), (weight * conf).sum()),
                  live_video=row(live_ok.mean(), live_conf.mean()))
    for k in ("affectnet_native", "affectnet_reweighted", "live_video"):
        r = result[k]
        print(f"{k:22} accuracy {r['accuracy']:.4f}  confidence {r['mean_confidence']:.4f}  gap {r['gap']:+.4f}")

    out = ROOT / "results" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "class_reweighting.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

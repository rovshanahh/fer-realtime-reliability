"""Calibration and selective prediction on live video (Tables 36, 37 and 40).

    python -m analysis.live_calibration

The offline temperature is read from results/calibration/temperature_scaling.json
and applied to the raw probabilities before smoothing. Confidence is the
probability of the emitted label. Writes results/analysis/live_calibration.json.
"""
import json

import numpy as np

from analysis.temporal_core import (ROOT, expected_calibration_error, labelled_sequences,
                                    scored_mask)

CONFIGS = [("none", 1.0, 1), ("voting", 1.0, 3), ("ema", 0.2, 1),
           ("hybrid", 0.2, 3), ("hybrid", 0.1, 9)]
THRESHOLDS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9]
BLOCK, RESAMPLES, SEED = 30, 2000, 123


def scored_frames(seqs, config, temperature=1.0):
    """Correctness and confidence for each sequence, scored frames only."""
    correct, conf = [], []
    for s in seqs:
        labels, stream = s.run(*config, temperature=temperature)
        i = np.where(scored_mask(s.detected, s.change))[0]
        correct.append(labels[i] == s.reference[i])
        conf.append(stream[i, labels[i]])
    return correct, conf


def gap_interval(seqs, config):
    """Block-bootstrap 95% interval of mean confidence minus accuracy."""
    rng = np.random.default_rng(SEED)
    num, den = np.zeros(RESAMPLES), np.zeros(RESAMPLES)
    for s in seqs:
        labels, stream = s.run(*config)
        m = scored_mask(s.detected, s.change)
        n = len(labels)
        diff = np.where(m, stream[np.arange(n), labels] - (labels == s.reference), 0.0)
        starts = rng.choice(n - BLOCK + 1, size=(RESAMPLES, n // BLOCK))
        for total, x in ((num, diff), (den, m)):
            c = np.r_[0, np.cumsum(x)]
            total += (c[starts + BLOCK] - c[starts]).sum(axis=1)
    return np.percentile(num / den, [2.5, 97.5]).tolist()


def main():
    t = json.loads((ROOT / "results/calibration/temperature_scaling.json").read_text())["temperature"]
    seqs = labelled_sequences()
    rows = []
    print(f"Offline temperature {t:.4f}\n")
    print(f"{'configuration':22}{'frames':>8}{'accuracy':>10}{'conf':>8}{'ECE':>8}{'ECE at T':>10}")
    for c in CONFIGS:
        ok, conf = map(np.concatenate, scored_frames(seqs, c))
        okt, conft = map(np.concatenate, scored_frames(seqs, c, t))
        r = dict(method=c[0], alpha=c[1], window=c[2], frames=len(ok),
                 accuracy=float(ok.mean()), mean_confidence=float(conf.mean()),
                 ece=expected_calibration_error(ok, conf),
                 ece_after_offline_temperature=expected_calibration_error(okt, conft),
                 accuracy_after_offline_temperature=float(okt.mean()),
                 selective=[dict(threshold=th, coverage=float((conf >= th).mean()),
                                 accuracy=float(ok[conf >= th].mean()),
                                 accepted=int((conf >= th).sum())) for th in THRESHOLDS])
        rows.append(r)
        print(f"{str(c):22}{r['frames']:>8}{r['accuracy']:>10.4f}{r['mean_confidence']:>8.4f}"
              f"{r['ece']:>8.4f}{r['ece_after_offline_temperature']:>10.4f}")

    gap = rows[0]["mean_confidence"] - rows[0]["accuracy"]
    interval = gap_interval(seqs, CONFIGS[0])
    print(f"\nLive gap {gap:+.4f}, 95% interval [{interval[0]:+.4f}, {interval[1]:+.4f}]")

    out = ROOT / "results" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "live_calibration.json").write_text(json.dumps(dict(
        temperature=t, configurations=rows, live_gap=gap, live_gap_ci95=interval), indent=2) + "\n")


if __name__ == "__main__":
    main()

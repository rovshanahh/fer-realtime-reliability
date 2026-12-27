"""Shared temporal functions, used by run_all.py and every script in analysis/.

Needs only NumPy and pandas, so all log-based analyses run without PyTorch,
the model checkpoint or the videos.
"""
from __future__ import annotations

import json
from collections import Counter, deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "anger", "contempt"]
NAME2ID = {name: i for i, name in enumerate(CLASSES)}
METHODS = ["none", "ema", "voting", "hybrid"]
INVALID = -1
MARGIN = 15


def load_scenarios(path=ROOT / "scenarios.json"):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def scenario_info(meta, participant, scenario):
    """Scenario definition with any participant-specific values applied."""
    info = dict(meta.get(scenario, {}))
    info.update(meta.get("participant_overrides", {}).get(participant, {}).get(scenario, {}))
    return info


def apply_method(probs, method, alpha, window):
    """Return (labels, probability stream, confidence) for one temporal mode.

    `probs` holds one softmax vector per frame, or None without a detection.
    The stream is always a real distribution, never a one-hot vote.
    """
    labels, stream, conf = [], [], []
    ema = None
    hist = deque(maxlen=window)
    for p in probs:
        if p is None:
            labels.append(INVALID); stream.append(None); conf.append(0.0)
            continue
        cur = p
        if method in ("ema", "hybrid"):
            ema = p.copy() if ema is None else alpha * p + (1 - alpha) * ema
            cur = ema / ema.sum()
        if method in ("voting", "hybrid"):
            hist.append(int(cur.argmax()))
            label = Counter(hist).most_common(1)[0][0]
        else:
            label = int(cur.argmax())
        labels.append(label); stream.append(cur); conf.append(float(cur.max()))
    return labels, stream, conf


def temporal_metrics(labels, stream, detected):
    """Return LFR, MSL, PJ-L1 and FDDR."""
    valid = [l for l in labels if l != INVALID]
    lfr = msl = None
    if valid:
        flips = sum(a != b for a, b in zip(valid[1:], valid[:-1]))
        msl = len(valid) / (flips + 1)
        if len(valid) >= 2:
            lfr = flips / (len(valid) - 1)
    sv = [s for s in stream if s is not None]
    pj = float(np.mean([np.abs(b - a).sum() for a, b in zip(sv[:-1], sv[1:])])) if len(sv) >= 2 else None
    fddr = 1.0 - sum(detected) / len(detected) if len(detected) else None
    return lfr, msl, pj, fddr


def reaction_delay(labels, change_frame, target, k=5):
    """Frames from the change to the first of k consecutive target labels."""
    if change_frame is None or target is None:
        return None
    clean = [(i, l) for i, l in enumerate(labels) if l != INVALID and i >= change_frame]
    for j in range(len(clean) - k + 1):
        if all(clean[j + o][1] == target for o in range(k)):
            return clean[j][0] - change_frame
    return None


def scored_mask(detected, change_frame, margin=MARGIN):
    """Detected frames outside the exclusion band.

    The band is [change - margin, change + margin), so margin=15 removes
    exactly 30 frames, 15 on each side. margin=0 removes none.
    """
    i = np.arange(len(detected))
    outside = (i < change_frame - margin) | (i >= change_frame + margin)
    return np.asarray(detected, dtype=bool) & outside


def frame_accuracy(labels, change_frame, src, tgt, margin=MARGIN):
    """Return overall, pre-change and post-change accuracy, and frames scored."""
    if change_frame is None or src is None or tgt is None:
        return None, None, None, 0
    labels = np.asarray(labels)
    i = np.arange(len(labels))
    scored = scored_mask(labels != INVALID, change_frame, margin)
    pre, post = scored & (i < change_frame), scored & (i >= change_frame)
    n = int(scored.sum())
    if n == 0:
        return None, None, None, 0
    correct = labels == np.where(i < change_frame, src, tgt)
    mean = lambda m: float(correct[m].mean()) if m.any() else None
    return mean(scored), mean(pre), mean(post), n


def temper(p, temperature):
    """Temperature scaling from probabilities, softmax(log p / T)."""
    if temperature == 1:
        return p
    z = np.log(np.maximum(p, 1e-300)) / temperature
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class Sequence:
    """Raw probability stream and reference labels for one recording."""

    def __init__(self, participant, scenario, meta, root=ROOT):
        path = Path(root) / f"results_{participant}" / "logs" / f"{participant}_{scenario}_none.csv"
        d = pd.read_csv(path)
        info = scenario_info(meta, participant, scenario)
        self.name = f"{participant} {scenario}"
        self.p = d[[f"p{i}" for i in range(8)]].to_numpy(float)
        self.detected = d.face_detected.to_numpy() == 1
        self.change = info.get("change_frame")
        self.src = NAME2ID[info["source_label"]]
        self.tgt = NAME2ID[info["target_label"]]
        if self.change is not None:
            self.reference = np.where(np.arange(len(d)) < self.change, self.src, self.tgt)

    def run(self, method, alpha=1.0, window=1, temperature=1.0):
        """Return the emitted labels and the stream as arrays."""
        p = temper(self.p, temperature)
        probs = [v if ok else None for v, ok in zip(p, self.detected)]
        labels, stream, _ = apply_method(probs, method, alpha, window)
        stream = np.array([np.zeros(8) if s is None else s for s in stream])
        return np.array(labels), stream


def labelled_sequences(root=ROOT):
    """The ten sequences with a reference transition frame, P1 S6 and P2 S1-S9."""
    meta = load_scenarios(Path(root) / "scenarios.json")
    keys = [("P1", "S6")] + [("P2", f"S{i}") for i in range(1, 10)]
    return [Sequence(p, s, meta, root) for p, s in keys]


def all_sequences(root=ROOT):
    """All thirteen sequences."""
    meta = load_scenarios(Path(root) / "scenarios.json")
    keys = [("P1", f"S{i}") for i in range(6, 10)] + [("P2", f"S{i}") for i in range(1, 10)]
    return [Sequence(p, s, meta, root) for p, s in keys]


def expected_calibration_error(correct, confidence, bins=15):
    """ECE with equal-width bins, each closed on the right."""
    idx = np.clip(np.ceil(confidence * bins).astype(int) - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs(correct[idx == b].mean() - confidence[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


def write_table(rows, path):
    """LaTeX summary table for one participant."""
    order = {m: i for i, m in enumerate(METHODS)}
    with Path(path).open("w", encoding="utf-8") as f:
        f.write("% Generated from the per-frame logs, do not edit by hand\n"
                "\\begin{tabular}{llrrrrr}\n\\toprule\n"
                "\\textbf{S} & \\textbf{Method} & \\textbf{LFR} & \\textbf{MSL} & "
                "\\textbf{PJ-L1} & \\textbf{FDDR} & \\textbf{Frame Acc.}\\\\\n\\midrule\n")
        for r in sorted(rows, key=lambda r: (r["scenario"], order[r["method"]])):
            acc = f"{r['frame_acc']:.4f}" if r["frame_acc"] is not None else "---"
            pj = "---" if r["method"] in ("voting", "hybrid") else f"{r['PJ_L1']:.4f}"
            f.write(f"{r['scenario']} & {r['method'].upper()} & {r['LFR']:.4f} & "
                    f"{r['MSL']:.2f} & {pj} & {r['FDDR']:.4f} & {acc}\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def summarise(rows):
    """Mean of each metric per method over the available scenarios."""
    out = {}
    for m in METHODS:
        s = [r for r in rows if r["method"] == m]
        out[m] = {}
        for k in ("LFR", "MSL", "PJ_L1", "FDDR", "frame_acc"):
            v = [r[k] for r in s if r[k] is not None]
            out[m][k] = float(np.mean(v)) if v else None
        out[m]["n_scenarios"] = len(s)
        out[m]["n_scenarios_with_frame_acc"] = sum(r["frame_acc"] is not None for r in s)
    return out

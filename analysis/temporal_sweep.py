"""Compare all 35 temporal configurations (manuscript Tables 14 to 17, Figure 7).

    python -m analysis.temporal_sweep

Every configuration is rebuilt from the stored raw probabilities. Writes
results/analysis/temporal_sweep.csv and temporal_sweep.json.
"""
import json

import numpy as np
import pandas as pd

from analysis.temporal_core import (ROOT, frame_accuracy, labelled_sequences,
                                    all_sequences, reaction_delay, scored_mask, temporal_metrics)

ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
WINDOWS = [3, 5, 7, 9, 11, 15]
CONFIGS = ([("none", 1.0, 1)]
           + [("ema", a, 1) for a in ALPHAS]
           + [("voting", 1.0, w) for w in WINDOWS]
           + [("hybrid", a, w) for a in (0.1, 0.2, 0.3, 0.4, 0.5) for w in (3, 5, 7, 9)])
CONTRASTS = [(("ema", 0.1, 1), ("none", 1.0, 1)),
             (("hybrid", 0.1, 9), ("none", 1.0, 1)),
             (("hybrid", 0.2, 3), ("none", 1.0, 1)),
             (("hybrid", 0.1, 9), ("hybrid", 0.2, 3))]
BLOCK, RESAMPLES, SEED = 30, 2000, 123


def name(c):
    return {"none": "none", "ema": f"ema a={c[1]}", "voting": f"voting w={c[2]}",
            "hybrid": f"hybrid a={c[1]} w={c[2]}"}[c[0]]


def evaluate(seq, config):
    labels, stream = seq.run(*config)
    ok = seq.detected
    lfr, msl, pj, _ = temporal_metrics(labels, [s if d else None for s, d in zip(stream, ok)], ok)
    row = dict(sequence=seq.name, configuration=name(config), LFR=lfr, MSL=msl, PJ_L1=pj)
    if seq.change is not None:
        row["accuracy"] = frame_accuracy(labels, seq.change, seq.src, seq.tgt)[0]
        row["accuracy_no_band"] = frame_accuracy(labels, seq.change, seq.src, seq.tgt, margin=0)[0]
        row["RD"] = reaction_delay(labels, seq.change, seq.tgt)
    return row


def non_dominated(t):
    """Configurations no other one matches or beats on both LFR and accuracy."""
    keep = []
    for a in t.itertuples():
        beaten = ((t.LFR <= a.LFR) & (t.accuracy >= a.accuracy)
                  & ((t.LFR < a.LFR) | (t.accuracy > a.accuracy))).any()
        if not beaten:
            keep.append(a.Index)
    return keep


def paired_bootstrap(seq, a, b):
    """95% intervals of a minus b, for LFR and accuracy, on the same blocks."""
    rng = np.random.default_rng(SEED)
    n, ok = len(seq.p), seq.detected
    starts = rng.choice(n - BLOCK + 1, size=(RESAMPLES, n // BLOCK))
    scored = scored_mask(ok, seq.change)
    csum = lambda x: np.r_[0, np.cumsum(x)]
    total = lambda c, length: (c[starts + length] - c[starts]).sum(axis=1)
    pairs = ok[1:] & ok[:-1]

    def rates(config):
        labels, _ = seq.run(*config)
        flips = pairs & (labels[1:] != labels[:-1])
        hits = scored & (labels == seq.reference)
        return (total(csum(flips), BLOCK - 1) / np.maximum(total(csum(pairs), BLOCK - 1), 1),
                total(csum(hits), BLOCK) / np.maximum(total(csum(scored), BLOCK), 1))

    ra, rb = rates(a), rates(b)
    return [np.percentile(x - y, [2.5, 97.5]).tolist() for x, y in zip(ra, rb)]


def main():
    assert len(CONFIGS) == 35
    out = ROOT / "results" / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    rows = pd.DataFrame([evaluate(s, c) for s in all_sequences() for c in CONFIGS])
    rows.to_csv(out / "temporal_sweep.csv", index=False)
    labelled = labelled_sequences()
    sub = rows[rows.sequence.isin([s.name for s in labelled])]
    cols = ["LFR", "MSL", "PJ_L1", "accuracy", "accuracy_no_band"]
    mean = sub.groupby("configuration", sort=False)[cols].mean()
    print(mean.round(4).to_string())
    front = non_dominated(mean)
    print("\nNon-dominated:", front)

    contrasts = []
    for a, b in CONTRASTS:
        res = {s.name: paired_bootstrap(s, a, b) for s in labelled}
        contrasts.append(dict(contrast=f"{name(a)} vs {name(b)}",
                              LFR_significant=sum(v[0][1] < 0 for v in res.values()),
                              accuracy_significant=sum(v[1][0] > 0 for v in res.values()),
                              intervals=res))
        c = contrasts[-1]
        print(f"{c['contrast']}: LFR {c['LFR_significant']}/10, accuracy {c['accuracy_significant']}/10")

    (out / "temporal_sweep.json").write_text(json.dumps(dict(
        averages=mean.reset_index().to_dict("records"), non_dominated=front,
        paired_bootstrap=contrasts), indent=2) + "\n")


if __name__ == "__main__":
    main()

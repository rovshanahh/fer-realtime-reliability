"""Rebuild metrics/, summary.json and table.tex from the per-frame logs.

    python -m analysis.recompute_metrics

Processing speed cannot be recovered from a log, so avg_FPS is kept as stored.
"""
import json

import numpy as np
import pandas as pd

from analysis.temporal_core import (METHODS, NAME2ID, ROOT, frame_accuracy, load_scenarios,
                                    reaction_delay, scenario_info, summarise,
                                    temporal_metrics, write_table)


def main():
    meta = load_scenarios()
    for part in ("P1", "P2"):
        out = ROOT / f"results_{part}"
        rows = []
        scenarios = sorted({f.stem.split("_")[1] for f in (out / "logs").glob("*.csv")})
        for scen in scenarios:
            info = scenario_info(meta, part, scen)
            cf, src, tgt = info["change_frame"], info["source_label"], info["target_label"]
            for m in METHODS:
                d = pd.read_csv(out / "logs" / f"{part}_{scen}_{m}.csv")
                path = out / "metrics" / f"{part}_{scen}_{m}.json"
                r = json.loads(path.read_text())
                stream = [p if ok else None for p, ok in
                          zip(d[[f"p{i}" for i in range(8)]].to_numpy(float), d.face_detected)]
                labels = d.label.tolist()
                lfr, msl, pj, fddr = temporal_metrics(labels, stream, d.face_detected.tolist())
                acc, pre, post, n = frame_accuracy(labels, cf, NAME2ID[src], NAME2ID[tgt])
                r.update(LFR=lfr, MSL=msl, PJ_L1=pj, FDDR=fddr,
                         RD_frames=reaction_delay(labels, cf, NAME2ID[tgt]),
                         frame_acc=acc, pre_acc=pre, post_acc=post, n_scored=n,
                         change_frame=cf, source=src, target=tgt)
                path.write_text(json.dumps(r, indent=2) + "\n")
                rows.append(r)
        summary = summarise(rows)
        (out / "summary.json").write_text(json.dumps(dict(rows=rows, summary=summary), indent=2) + "\n")
        write_table(rows, out / "table.tex")
        print(part, {m: None if s["frame_acc"] is None else round(s["frame_acc"], 4)
                     for m, s in summary.items()})


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Export the five-participant video session into docs/gaze-live/data.json.

Reads what scripts/neon_v1_preprocess.py wrote into
pupil_eye_tracking/version1_processed/: recordings.csv (who watched which
video, and when it started), applied_offsets.json (the corrections), and each
recording's gaze.csv (200 Hz, already trimmed to the 240 s clip and mapped
into stimulus pixels, 1920x1080).

Keeps only valid samples (>= 3 tags, not in a blink, glasses worn) and
decimates them to ~60 Hz, as export_gaze_web.py does for the photograph
session. Off-screen samples are kept, so a trail can leave the frame and come
back; the page clips them, and leaves them out of the heat map.

The two videos are separate files in docs/media/, re-encoded once:

    for n in pet human; do
      ffmpeg -y -i "stimulus_video/$n-vision-169.mp4" \\
        -vf "scale=960:540,fps=30" -c:v libx264 -preset slow -crf 28 \\
        -pix_fmt yuv420p -c:a aac -b:a 64k -ac 1 -movflags +faststart \\
        docs/media/walk-$n-960.mp4
    done

Usage
-----
    .venv/bin/python scripts/export_gaze_live_web.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "pupil_eye_tracking" / "version1_processed"
OUT = ROOT / "docs" / "gaze-live"
STIM_W, STIM_H, CLIP_S = 1920, 1080, 240.0
TARGET_HZ = 60.0

VIDEOS = {
    "human": {"src": "../media/walk-human-960.mp4", "label": "Human eye height",
              "short": "Human", "color": "#8fb8d8"},
    "pet": {"src": "../media/walk-pet-960.mp4", "label": "Dog eye height",
            "short": "Dog", "color": "#d8a657"},
}
# How each participant's gaze was corrected; see neon_v1_preprocess.py.
CALIBRATION = {
    "shawn": "four-tag calibration",
    "lucas": "screen fit, vertical only",
}
CALIBRATION_BY_LABEL = {"P1_ruyi_pet": "screen fit, vertical only"}


def main():
    recs = pd.read_csv(SRC / "recordings.csv").sort_values(["pid", "stimulus"])
    offsets = json.loads((SRC / "applied_offsets.json").read_text())
    step = max(1, round(200.0 / TARGET_HZ))
    out = []
    for r in recs.itertuples():
        g = pd.read_csv(SRC / r.label / "gaze.csv")
        n_all = len(g)
        g = g[g.valid].iloc[::step]
        off = offsets.get(r.label, offsets.get(r.participant, [0.0, 0.0]))
        cal = CALIBRATION_BY_LABEL.get(r.label, CALIBRATION.get(r.participant, "none"))
        out.append({
            "pid": r.pid, "stimulus": r.stimulus,
            "participant": r.participant[:1].upper() + r.participant[1:],   # display name
            "label": r.label, "start_s": float(r.start_s),
            "calibration": cal, "offset": [round(float(v), 1) for v in off],
            "valid_share": round(len(g) * step / n_all, 3),
            "on_screen_share": round(float(g.on_screen.mean()), 3),
            "t": [round(float(v), 3) for v in g.t_stim_s],
            "x": [int(round(v)) for v in g.stim_x],
            "y": [int(round(v)) for v in g.stim_y],
        })
        print(f"{r.label:18s} {len(g):6d} samples  calibration: {cal}")
    data = {"stim_w": STIM_W, "stim_h": STIM_H, "duration_s": CLIP_S,
            "hz": round(200.0 / step, 1), "videos": VIDEOS, "recordings": out}
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "data.json"
    p.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {p.relative_to(ROOT)}  {p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

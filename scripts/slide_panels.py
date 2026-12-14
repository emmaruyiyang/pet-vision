"""High-resolution frame panels with gaze overlays, for the interview-results deck.

Each panel is one second of the stimulus video (frame at the middle of the
second, 1280x720) with every participant's gaze drawn on it, in the same
participant colours as the analysis figures:
  * "path": the gaze path within the second, ending in a dot (objects slide);
  * "dots": the gaze samples within the second as small dots plus a ring at
    each participant's mean (synchrony slide).
Writes JPEGs to the folder given as the only argument.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from neon_common import PIDS, W, H, grab, load_all  # noqa: E402

PCOL = {"P1": "#ff8a80", "P2": "#80d8ff", "P3": "#b9f6ca", "P4": "#ffd180", "P5": "#ea80fc"}
PW, PH = 1280, 720

PANELS = [  # (file, view, second, style)
    ("obj_069_human", "human", 69, "path"), ("obj_069_pet", "pet", 69, "path"),
    ("obj_127_human", "human", 127, "path"), ("obj_127_pet", "pet", 127, "path"),
    ("sync_069_human", "human", 69, "dots"), ("sync_042_pet", "pet", 42, "dots"),
    ("sync_124_pet", "pet", 124, "dots"), ("sync_165_human", "human", 165, "dots"),
]


def panel(data, view, t0, style, out):
    img = grab(view, t0 + 0.5, width=PW)
    fig = plt.figure(figsize=(PW / 100, PH / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, extent=[0, W, H, 0])
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    for pid in PIDS:
        g = data[(pid, view)]
        g = g[(g.t >= t0) & (g.t < t0 + 1)]
        if len(g) < 3:
            continue
        xs, ys = g.x.values, g.y.values
        if style == "path":
            ax.plot(xs, ys, "-", color="#09090b", lw=4.4, alpha=.45, solid_capstyle="round")
            ax.plot(xs, ys, "-", color=PCOL[pid], lw=2.2, alpha=.95, solid_capstyle="round")
            ax.scatter(xs[-1:], ys[-1:], s=90, color=PCOL[pid], edgecolor="#09090b", lw=1.2, zorder=3)
        else:
            ax.scatter(xs, ys, s=7, color=PCOL[pid], alpha=.55, lw=0)
            ax.scatter([xs.mean()], [ys.mean()], s=420, facecolor="none",
                       edgecolor="#09090b", lw=5, zorder=3)
            ax.scatter([xs.mean()], [ys.mean()], s=420, facecolor="none",
                       edgecolor=PCOL[pid], lw=2.6, zorder=4)
    fig.savefig(out, dpi=100, pil_kwargs={"quality": 90})
    plt.close(fig)


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    data = load_all()
    for name, view, t0, style in PANELS:
        panel(data, view, t0, style, out / f"{name}.jpg")
        print(name)


if __name__ == "__main__":
    main()

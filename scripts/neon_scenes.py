#!/usr/bin/env python3
"""Scenes A-H: how alike the five participants looked, per view (analysis 4).

A scene is a place (data/questionnaire/scene_board/segments.json), so A, E and F
pool more than one stretch of the video. Per scene and view:

  heat map      each participant's gaze over all the scene's stretches,
                Gaussian sigma 60 stimulus px on a 192x108 grid, normalised to
                sum 1; the group map is the mean of the five, so each person
                weighs the same however much valid gaze they have.
  isc_r         inter-subject consistency: mean Pearson r over the 10 pairs of
                participants' maps.
  isc_base_r    the same r for pairs of DIFFERENT participants in DIFFERENT
                scenes of the same view. It is what centre bias and each
                view's framing give on their own; isc_r - isc_base_r is the
                part that belongs to the scene.
  entropy       Shannon entropy of the group map / log(cells): 1 = gaze spread
                evenly over the frame, lower = concentrated.
  spread_px     RMS distance of the pooled gaze (each person weighted equally)
                from the group centroid.
  sync_z        mean per-second synchrony z from neon_sync.py (run that first).

The maps are in SCREEN coordinates. During walking stretches the camera moves,
so a scene's map says where on the screen people looked, not at which object;
the representative frame under it is one moment of the scene. Scenes differ a
lot in length (D 4 s ... G and H 60 s), and longer scenes give smoother, more
alike maps, which lifts isc_r by itself.

Writes analysis/neon_v1/scenes.csv and scenes_grid.png.

Usage:  .venv/bin/python scripts/neon_scenes.py [--light]   (--light: white-ground figure, scenes_grid_light.png)
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neon_common as nc  # noqa: E402

# H is two places with one frame each on the scene board (H1 190 s, H2 228 s):
# the lobby and lounge, then the corridor and the stairs. Split where the
# corridor with the stairs first comes into view, ~212 s (checked on a 2 s
# contact sheet of the human video).
H_SPLIT = 212
SCENES = ["A", "B", "C", "D", "E", "F", "G", "H1", "H2"]
SUB = {"H1": ("H", 180, H_SPLIT, "Indoor: apartment lobby and lounge", 190),
       "H2": ("H", H_SPLIT, 240, "Indoor: corridor and stairs to the second floor", 228)}


def scene_spans():
    sp = {}
    for s in nc.segments():
        sp.setdefault(s["scene"], []).append((s["start_s"], s["end_s"]))
    for k, (_, a, b, _, _) in SUB.items():
        sp[k] = [(a, b)]
    return sp


def scene_frame(sc, v):
    if sc in SUB:
        from PIL import Image
        s = SUB[sc][4]
        return np.asarray(Image.open(nc.FRAMES / f"{v}_{s:03d}.jpg").convert("RGB")), s
    return nc.scene_frame(sc, v)


def main():
    nc.set_theme("--light" in sys.argv)
    data = nc.load_all()
    spans = scene_spans()
    names = {s["scene"]: s["what"] for s in nc.segments()}
    names.update({  # one name per place, from scenes.json
        s["scene"]: s["name"] for s in __import__("json").loads((nc.SCENE_DIR / "scenes.json").read_text())})
    names.update({k: v[3] for k, v in SUB.items()})
    sync = pd.read_csv(nc.OUT / "sync_1s.csv")

    maps = {}       # (view, scene, pid) -> map
    pooled = {}     # (view, scene) -> list of (x, y) arrays per pid
    for v in nc.VIEWS:
        for sc in SCENES:
            pooled[(v, sc)] = []
            for p in nc.PIDS:
                g = data[(p, v)]
                m = np.zeros(len(g), bool)
                for a, b in spans[sc]:
                    m |= (g.t >= a) & (g.t < b)
                g = g[m]
                pooled[(v, sc)].append((g.x.values, g.y.values))
                maps[(v, sc, p)] = nc.heat(g.x.values, g.y.values) if len(g) > 50 else None

    rows = []
    group = {}
    for v in nc.VIEWS:
        # cross-scene baseline for this view
        base = []
        for s1, s2 in combinations(SCENES, 2):
            for p1 in nc.PIDS:
                for p2 in nc.PIDS:
                    if p1 == p2:
                        continue
                    a, b = maps[(v, s1, p1)], maps[(v, s2, p2)]
                    if a is not None and b is not None:
                        base.append(np.corrcoef(a.ravel(), b.ravel())[0, 1])
        base_r = float(np.mean(base))
        for sc in SCENES:
            ms = [maps[(v, sc, p)] for p in nc.PIDS if maps[(v, sc, p)] is not None]
            rs = [np.corrcoef(a.ravel(), b.ravel())[0, 1] for a, b in combinations(ms, 2)]
            gm = np.mean(ms, axis=0)
            group[(v, sc)] = gm
            q = gm[gm > 0]
            ent = float(-(q * np.log(q)).sum() / np.log(gm.size))
            # pooled spread, each participant weighted equally
            cx = np.mean([x.mean() for x, y in pooled[(v, sc)] if len(x)])
            cy = np.mean([y.mean() for x, y in pooled[(v, sc)] if len(x)])
            ms2 = np.mean([np.mean((x - cx) ** 2 + (y - cy) ** 2) for x, y in pooled[(v, sc)] if len(x)])
            inside = np.zeros(len(sync), bool)
            for a, b in spans[sc]:
                inside |= (sync.t_start_s >= a) & (sync.t_start_s < b)
            secs = sync[inside]
            gy = np.sum(gm, axis=1)
            rows.append(dict(
                view=v, scene=sc, name=names[sc],
                seconds=sum(b - a for a, b in spans[sc]),
                stretches=" + ".join(f"{a}-{b}" for a, b in spans[sc]),
                n_participants=len(ms), isc_r=np.mean(rs), isc_min_r=np.min(rs),
                isc_base_r=base_r, isc_above_base=np.mean(rs) - base_r,
                entropy=ent, spread_px=float(np.sqrt(ms2)),
                centroid_x=cx, centroid_y=cy,
                sync_z=secs[f"{v}_sync_z"].mean(), disp_px=secs[f"{v}_disp_px"].mean()))
    df = pd.DataFrame(rows)
    df.to_csv(nc.OUT / "scenes.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 220)
    print(df.drop(columns=["name", "stretches"]).round(3).to_string())

    # ---- figure ------------------------------------------------------------
    import matplotlib.pyplot as plt
    nc.dark_style()
    fig, axs = plt.subplots(len(SCENES), 2, figsize=(11.5, 3.375 * len(SCENES)))
    for j, v in enumerate(nc.VIEWS):
        axs[0, j].set_title(nc.VIEW_LABEL[v], color=nc.COLOR[v], fontsize=12, pad=26)
        vmax = max(group[(v, sc)].max() for sc in SCENES)
        for i, sc in enumerate(SCENES):
            a = axs[i, j]
            img, s = scene_frame(sc, v)
            a.imshow(img, extent=(0, nc.W, nc.H, 0))
            a.imshow(group[(v, sc)], cmap="inferno", alpha=0.55, interpolation="bilinear",
                     extent=(0, nc.W, nc.H, 0), vmin=0, vmax=group[(v, sc)].max())
            a.set_xlim(0, nc.W)
            a.set_ylim(nc.H, 0)
            a.set_xticks([])
            a.set_yticks([])
            r = df[(df.view == v) & (df.scene == sc)].iloc[0]
            a.text(0.0, 1.015, f"{sc} · {r['name']}" if j == 0 else sc, transform=a.transAxes,
                   ha="left", va="bottom", fontsize=9.5, color=nc.TEXT)
            a.text(1.0, 1.015, f"{r.seconds:.0f} s · frame {s} s", transform=a.transAxes,
                   ha="right", va="bottom", fontsize=8, color=nc.DIM)
            a.text(0.012, 0.03,
                   f"consistency r {r.isc_r:.2f} (baseline {r.isc_base_r:.2f})   "
                   f"entropy {r.entropy:.2f}   synchrony z {r.sync_z:+.2f}",
                   transform=a.transAxes, fontsize=7.6, color="white",
                   bbox=dict(facecolor="#09090b", alpha=0.7, lw=0, pad=2.5))
    fig.text(0.01, 0.006,
             "Group heat map: 5 participants, each weighted equally, Gaussian σ 60 px, all of the scene's stretches. "
             "Screen coordinates — during walking stretches the camera moves,\nso a map shows where on the "
             "screen people looked, not which object; the frame under it is one moment.\nScenes differ in length "
             "(D 4 s … G 60 s; H is split into H1 lobby 180–212 s and H2 stairs 212–240 s); longer scenes give smoother, more alike maps.",
             fontsize=7.5, color=nc.DIM, va="bottom")
    fig.suptitle("Scenes A–H: where the five participants looked, per view", x=0.01, ha="left",
                 fontsize=13, y=0.997)
    fig.tight_layout(rect=(0, 0.022, 1, 0.99))
    fig.savefig(nc.OUT / f"scenes_grid{nc.SUFFIX}.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()

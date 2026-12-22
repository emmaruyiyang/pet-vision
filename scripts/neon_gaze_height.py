#!/usr/bin/env python3
"""Gaze height: do people look higher in the dog-height view? (analysis 2)

Hypothesis to test: at dog height the eye-level information people normally
use (signs, faces, shopfronts) sits high in the frame or out of it, so viewers
look higher to find it.

Two readings, per participant and view (5 people, paired across views):

1. Gaze y in the frame (screen coordinates): median, and % of frame height.

2. Gaze relative to a per-frame GROUND LINE from the segmentation
   (analysis/aoi/stimulus_seg/<view>_labels.npz, SegFormer-B4 / ADE20K, 5 Hz). The line
   is where visible ground ends: for each label column, the topmost cell of the
   AOI group "ground" (floor, road, sidewalk, path, grass-free earth, stairs ...
   see aoi_frames.py); the frame's line is the median over the columns that
   contain ground, then a 3 s running median over time. Frames with ground in
   < 20% of columns get no line.
     share_above   share of gaze samples above the line
     area_above    share of the frame above the line, averaged over the same
                   samples' frames -- what share_above would be if gaze fell
                   anywhere at random
     bias_above    share_above - area_above
     dist_frac     signed distance gaze -> line, in frame heights (+ = above)

   Weaknesses, checked on ground_line_check.png: the ground line is not the
   true horizon -- in a street it is where the pavement meets the buildings,
   below the horizon, and nearer when buildings are close; indoors it is where
   the floor meets the walls. Grass is "vegetation", not ground, so on the lawn
   the line follows the path. Motion blur in the dog view makes low walls read
   as ground at times, which pushes the line up. It is a scene-relative
   reference ("above or below the walkable surface"), not eye level.

Writes analysis/neon_v1/gaze_height.csv (per participant x view),
gaze_height_by_scene.csv, gaze_height.png, ground_line_check.png.

Usage:  .venv/bin/python scripts/neon_gaze_height.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neon_common as nc  # noqa: E402
from aoi_frames import NAMES as AOI_NAMES, build_lut  # noqa: E402

SEG = nc.ROOT / "analysis" / "aoi" / "stimulus_seg"
GROUND = AOI_NAMES.index("ground")
MIN_COLS = 0.20


def ground_line(view):
    d = np.load(SEG / f"{view}_labels.npz")
    names = {i: n for i, n in enumerate(d["names"])}
    lut = build_lut(names)
    g = lut[d["labels"]] == GROUND                    # (n, 144, 256)
    n, gh, gw = g.shape
    has = g.any(axis=1)                               # (n, cols)
    top = np.where(has, g.argmax(axis=1), np.nan)     # topmost ground row per column
    frac = has.mean(axis=1)
    with np.errstate(all="ignore"):
        line = np.nanmedian(top, axis=1)
    line[frac < MIN_COLS] = np.nan
    # 3 s running median, ignoring gaps
    k = 15
    s = pd.Series(line).rolling(k, center=True, min_periods=5).median().values
    return d["t"].astype(float), s / gh, frac, g    # line as fraction of frame height (0 = top)


def main():
    data = nc.load_all()
    lines = {v: ground_line(v) for v in nc.VIEWS}
    rows, scene_rows = [], []
    rel = {v: [] for v in nc.VIEWS}
    for v in nc.VIEWS:
        t5, line, frac, _ = lines[v]
        for p in nc.PIDS:
            gz = data[(p, v)]
            yf = gz.y.values / nc.H
            idx = np.clip(np.round(gz.t.values * 5).astype(int), 0, len(line) - 1)
            L = line[idx]
            ok = ~np.isnan(L)
            above = yf[ok] < L[ok]
            dist = L[ok] - yf[ok]
            rel[v].append(dist)
            rows.append(dict(
                pid=p, participant=nc.NAMES[p], view=v, samples=len(gz),
                median_y_px=np.median(gz.y), mean_y_px=gz.y.mean(),
                median_y_pct_from_top=100 * np.median(yf),
                share_upper_half=np.mean(yf < 0.5),
                samples_with_line=int(ok.sum()), share_above=above.mean(),
                area_above=np.mean(L[ok]), bias_above=above.mean() - np.mean(L[ok]),
                dist_frac_mean=dist.mean(), dist_frac_median=np.median(dist)))
        # by scene, each participant weighted equally
        for s in "ABCDEFGH":
            spans = [(x["start_s"], x["end_s"]) for x in nc.segments() if x["scene"] == s]
            vals = []
            for p in nc.PIDS:
                gz = data[(p, v)]
                m = np.zeros(len(gz), bool)
                for a, b in spans:
                    m |= (gz.t >= a) & (gz.t < b)
                gz = gz[m]
                yf = gz.y.values / nc.H
                idx = np.clip(np.round(gz.t.values * 5).astype(int), 0, len(line) - 1)
                L = line[idx]
                ok = ~np.isnan(L)
                vals.append((np.median(yf), (yf[ok] < L[ok]).mean() if ok.any() else np.nan,
                             np.nanmean(L[ok]) if ok.any() else np.nan, ok.mean()))
            vals = np.array(vals)
            scene_rows.append(dict(view=v, scene=s, median_y_pct_from_top=100 * np.nanmean(vals[:, 0]),
                                   share_above=np.nanmean(vals[:, 1]), area_above=np.nanmean(vals[:, 2]),
                                   bias_above=np.nanmean(vals[:, 1] - vals[:, 2]),
                                   line_coverage=np.nanmean(vals[:, 3])))
    df = pd.DataFrame(rows)
    df.to_csv(nc.OUT / "gaze_height.csv", index=False, float_format="%.4f")
    sdf = pd.DataFrame(scene_rows)
    sdf.to_csv(nc.OUT / "gaze_height_by_scene.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 220)
    print(df.round(3).to_string())
    w = df.pivot(index="pid", columns="view")
    for k in ("median_y_pct_from_top", "share_upper_half", "share_above", "area_above", "bias_above",
              "dist_frac_mean"):
        dd = w[(k, "pet")] - w[(k, "human")]
        print(f"{k:24s} human {w[(k, 'human')].mean():.3f}  dog {w[(k, 'pet')].mean():.3f}  "
              f"dog-human mean {dd.mean():+.3f}  per person {np.round(dd.values, 3)}")
    for v in nc.VIEWS:
        t5, line, frac, _ = lines[v]
        print(v, "line coverage", np.mean(~np.isnan(line)).round(3), "median line", np.nanmedian(line).round(3))
    print(sdf.round(3).to_string())

    # ---- figures -----------------------------------------------------------
    import matplotlib.pyplot as plt
    nc.dark_style()
    fig, axs = plt.subplots(1, 4, figsize=(15.5, 4.3), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.5]))

    def paired(a, key, title, ylabel, pct=True, ref=None):
        for p in nc.PIDS:
            h = df[(df.pid == p) & (df.view == "human")][key].iloc[0]
            d = df[(df.pid == p) & (df.view == "pet")][key].iloc[0]
            f = 100 if pct else 1
            a.plot([0, 1], [h * f, d * f], color="#ffffff", alpha=0.35, lw=1)
            a.scatter([0], [h * f], color=nc.COLOR["human"], s=26, zorder=3)
            a.scatter([1], [d * f], color=nc.COLOR["pet"], s=26, zorder=3)
            a.text(1.06, d * f, p, fontsize=7, color=nc.DIM, va="center")
        if ref is not None:
            for j, v in enumerate(nc.VIEWS):
                r = df[df.view == v][ref].mean() * 100
                a.plot([j - 0.18, j + 0.18], [r, r], color=nc.COLOR[v], ls=":", lw=1.2)
        a.set_xticks([0, 1], ["Human", "Dog"])
        a.set_xlim(-0.4, 1.4)
        a.set_title(title, fontsize=9.5, loc="left")
        a.set_ylabel(ylabel)

    paired(axs[0], "median_y_pct_from_top", "Gaze height in the frame",
           "Median gaze y (% of frame height from top)", pct=False)
    axs[0].invert_yaxis()
    paired(axs[1], "share_above", "Gaze above the ground line",
           "% of gaze above the ground line", ref="area_above")
    axs[1].text(0.02, 0.02, "dotted: % of the frame above the line\n(chance)", transform=axs[1].transAxes,
                fontsize=7, color=nc.DIM)
    paired(axs[2], "bias_above", "Above-line bias",
           "% above line − % of frame above line")
    axs[2].axhline(0, color=nc.DIM, lw=0.6)
    bins = np.linspace(-0.6, 0.8, 57)
    for v in nc.VIEWS:
        # each participant weighted equally
        hs = [np.histogram(r, bins=bins, density=True)[0] for r in rel[v]]
        axs[3].plot(0.5 * (bins[1:] + bins[:-1]), np.mean(hs, 0), color=nc.COLOR[v], lw=1.4,
                    label=nc.VIEW_LABEL[v])
    axs[3].axvline(0, color=nc.DIM, lw=0.8)
    axs[3].set_xlabel("Gaze relative to the ground line (frame heights; + = above)")
    axs[3].set_ylabel("Density (participants weighted equally)")
    axs[3].set_title("Where gaze sits relative to the walkable surface", fontsize=9.5, loc="left")
    axs[3].legend(fontsize=7.5, loc="upper right")
    fig.suptitle("Gaze height, human vs dog view — 5 participants, paired (descriptive)", x=0.01,
                 ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(nc.OUT / "gaze_height.png", dpi=150)
    plt.close(fig)

    # check figure: the line on sample frames, one per scene
    times = [8, 30, 60, 70, 86, 105, 140, 200]
    fig, axs = plt.subplots(4, 4, figsize=(15, 8.8))
    for j, v in enumerate(nc.VIEWS):
        t5, line, frac, g = lines[v]
        for i, t in enumerate(times):
            a = axs[(i // 4) * 2 + j, i % 4]
            k = int(round(t * 5))
            img = nc.grab(v, t5[k], width=512)
            a.imshow(img, extent=(0, 1, 1, 0), aspect="auto")
            ov = np.zeros(g[k].shape + (4,))
            ov[g[k]] = (0.3, 0.6, 1.0, 0.35)
            a.imshow(ov, extent=(0, 1, 1, 0), aspect="auto")
            if not np.isnan(line[k]):
                a.axhline(line[k], color="#ffd678", lw=1.6)
            a.set_xticks([])
            a.set_yticks([])
            a.set_title(f"{nc.VIEW_SHORT[v]} · {t5[k]:.1f} s · scene {nc.scene_of(t5[k])}", fontsize=8,
                        loc="left", color=nc.COLOR[v])
    fig.suptitle("Ground line check — blue: segmented ground; gold: ground line (median topmost ground "
                 "cell over columns, 3 s running median)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(nc.OUT / "ground_line_check.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()

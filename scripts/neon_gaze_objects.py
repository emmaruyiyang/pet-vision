#!/usr/bin/env python3
"""Analysis 1: what the Neon participants looked AT, human eye height vs dog eye height.

The two stimulus videos share a timeline but not a picture, so the views are
compared through object classes. Every valid on-screen gaze sample is given the
class under it, from the 5 Hz SegFormer-B4 / ADE20K segmentation of the video
it was watching (analysis/aoi/stimulus_seg/, scripts/segment_stimulus_video.py), grouped
into the project's AOI classes (scripts/aoi_frames.py).

Two numbers per class, as in gaze_aoi.py:
  DWELL  share of gaze samples on the class: what people looked at
  BIAS   dwell minus the class's AREA share of the frames they were looking at:
         positive = the class pulled gaze beyond its size on screen. This is the
         number to compare across views, because the dog frame simply contains
         more ground.

Gaze error is ~1.5-2 deg (~100 stim px), so besides the class at the exact gaze
cell ("point") a "soft" version takes the class mix within a Gaussian of
sigma 40 px around it. Findings that hold in both are the ones to trust.

Every participant weighs the same: shares are computed per participant, then
averaged. n = 5 per view; everyone but ruyi watched dog first.

Writes analysis/neon_v1/objects_*.csv and objects_*.png.

Usage
-----
    .venv/bin/python scripts/neon_gaze_objects.py
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aoi_frames import NAMES, build_lut  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "pupil_eye_tracking" / "version1_processed"
SEG = ROOT / "analysis" / "aoi" / "stimulus_seg"
OUT = ROOT / "analysis" / "neon_v1"
SCENES = ROOT / "data" / "questionnaire" / "scene_board" / "segments.json"
VIDEO = {"human": str(ROOT / "data" / "stimulus_video" / "human-vision-169.mp4"),
         "pet": str(ROOT / "data" / "stimulus_video" / "pet-vision-169.mp4")}
SW, SH = 1920, 1080
GW, GH = 256, 144
CELL = SW / GW                      # 7.5 stimulus px per label cell
SOFT_SIGMA = 40 / CELL              # 40 stimulus px, in cells
RATE = 5.0
K = len(NAMES)
VIEWS = ["human", "pet"]
VLABEL = {"human": "Human eye height", "pet": "Dog eye height"}
VCOL = {"human": "#8fb8d8", "pet": "#d8a657"}
# same per-participant colours as the synchrony contact sheets (neon_sync.py)
PCOL = {"P1": "#ff8a80", "P2": "#80d8ff", "P3": "#b9f6ca", "P4": "#ffd180", "P5": "#ea80fc"}
CCOL = {"ground": "#8a8a8a", "vegetation": "#6aa84f", "furniture": "#b4835a",
        "human": "#e06666", "vehicle": "#6fa8dc", "structure": "#c9b28f",
        "sky": "#9fc5e8", "signage": "#f1c232", "door": "#8e7cc3",
        "animal": "#e69138", "other": "#444444"}


def load_seg(view):
    d = np.load(SEG / f"{view}_labels.npz")
    names = {i: str(n) for i, n in enumerate(d["names"])}
    return build_lut(names)[d["labels"]].astype(np.uint8), d["t"]


def soft_maps(groups):
    """(n,GH,GW) AOI index -> (n,K,GH,GW) float32 class mix within sigma 40 px."""
    out = np.empty((len(groups), K, GH, GW), np.float32)
    for i, g in enumerate(groups):
        for k in range(K):
            out[i, k] = gaussian_filter((g == k).astype(np.float32), SOFT_SIGMA, mode="nearest")
    return out


def recordings():
    for d in sorted(PROC.iterdir()):
        if d.is_dir() and (d / "gaze.csv").exists() and d.name[:2] in ("P1", "P2", "P3", "P4", "P5"):
            pid, name, view = d.name.split("_")[:3]
            yield pid, name, view, d / "gaze.csv"


def main():
    OUT.mkdir(exist_ok=True)
    seg, soft, area = {}, {}, {}
    for v in VIEWS:
        g, t = load_seg(v)
        seg[v] = g
        soft[v] = soft_maps(g)
        area[v] = np.stack([np.bincount(f.ravel(), minlength=K) for f in g]) / (GH * GW)
        print(v, g.shape, "frames")

    rows = []                                  # one row per gaze sample (compact)
    for pid, name, view, path in recordings():
        df = pd.read_csv(path, usecols=["t_stim_s", "stim_x", "stim_y", "on_screen", "valid"])
        df = df[df.valid & df.on_screen & (df.t_stim_s >= 0) & (df.t_stim_s < 240)]
        fi = np.clip(np.rint(df.t_stim_s.values * RATE).astype(int), 0, len(seg[view]) - 1)
        cx = np.clip((df.stim_x.values / CELL).astype(int), 0, GW - 1)
        cy = np.clip((df.stim_y.values / CELL).astype(int), 0, GH - 1)
        point = seg[view][fi, cy, cx]
        sm = soft[view][fi, :, cy, cx]                       # (n, K)
        sm = sm / sm.sum(1, keepdims=True)
        rows.append(pd.DataFrame({"pid": pid, "name": name, "view": view,
                                  "t": df.t_stim_s.values, "sec": df.t_stim_s.values.astype(int),
                                  "frame": fi, "point": point, **{f"soft_{c}": sm[:, k] for k, c in enumerate(NAMES)}}))
        print(pid, name, view, len(df), "samples")
    S = pd.concat(rows, ignore_index=True)

    def shares(sub, mode):
        if mode == "point":
            return np.bincount(sub.point.values, minlength=K) / len(sub)
        return sub[[f"soft_{c}" for c in NAMES]].values.mean(0)

    def area_at(sub, view):
        return area[view][sub.frame.values].mean(0)

    # ---------- overall, per participant ----------
    per = []
    for (pid, name, view), sub in S.groupby(["pid", "name", "view"]):
        a = area_at(sub, view)
        for mode in ("point", "soft"):
            d = shares(sub, mode)
            for k, c in enumerate(NAMES):
                per.append(dict(pid=pid, name=name, view=view, mode=mode, cls=c,
                                dwell=d[k], area=a[k], bias=d[k] - a[k]))
    per = pd.DataFrame(per)
    per.to_csv(OUT / "objects_by_participant.csv", index=False, float_format="%.4f")

    summ = (per.groupby(["mode", "view", "cls"])[["dwell", "area", "bias"]].mean().reset_index())
    piv = per.pivot_table(index=["mode", "pid", "cls"], columns="view", values="bias").reset_index()
    piv["diff"] = piv["pet"] - piv["human"]
    agree = piv.groupby(["mode", "cls"])["diff"].agg(
        mean_diff="mean", n_pet_higher=lambda x: int((x > 0).sum())).reset_index()
    summ = summ.merge(agree, on=["mode", "cls"])
    summ.to_csv(OUT / "objects_summary.csv", index=False, float_format="%.4f")

    # ---------- per second, both views ----------
    sec_rows = []
    for v in VIEWS:
        Sv = S[S.view == v]
        for s in range(240):
            sub = Sv[Sv.sec == s]
            if sub.empty:
                continue
            per_p = [shares(g, "soft") for _, g in sub.groupby("pid") if len(g) >= 20]
            if len(per_p) < 3:
                continue
            d = np.mean(per_p, 0)
            fr = np.arange(int(s * RATE), int((s + 1) * RATE))
            a = area[v][np.clip(fr, 0, len(area[v]) - 1)].mean(0)
            sec_rows.append(dict(view=v, sec=s, n=len(per_p),
                                 **{f"dwell_{c}": d[k] for k, c in enumerate(NAMES)},
                                 **{f"area_{c}": a[k] for k, c in enumerate(NAMES)}))
    sec = pd.DataFrame(sec_rows)
    h = sec[sec.view == "human"].set_index("sec")
    p = sec[sec.view == "pet"].set_index("sec")
    common = h.index.intersection(p.index)
    dc = [f"dwell_{c}" for c in NAMES]
    ac = [f"area_{c}" for c in NAMES]
    cmp_ = pd.DataFrame(index=common)
    cmp_["tv_dwell"] = 0.5 * np.abs(h.loc[common, dc].values - p.loc[common, dc].values).sum(1)
    cmp_["tv_area"] = 0.5 * np.abs(h.loc[common, ac].values - p.loc[common, ac].values).sum(1)
    bh = h.loc[common, dc].values - h.loc[common, ac].values
    bp = p.loc[common, dc].values - p.loc[common, ac].values
    cmp_["bias_gap"] = 0.5 * np.abs(bh - bp).sum(1)
    cmp_["top_human"] = [NAMES[i] for i in h.loc[common, dc].values.argmax(1)]
    cmp_["top_pet"] = [NAMES[i] for i in p.loc[common, dc].values.argmax(1)]
    cmp_["top_bias_human"] = [NAMES[i] for i in bh.argmax(1)]
    cmp_["top_bias_pet"] = [NAMES[i] for i in bp.argmax(1)]
    scenes = json.loads(SCENES.read_text())
    cmp_["scene"] = [next((x["scene"] for x in scenes if x["start_s"] <= s < x["end_s"]), "") for s in common]
    sec.to_csv(OUT / "objects_by_second.csv", index=False, float_format="%.4f")
    cmp_.reset_index(names="sec").to_csv(OUT / "objects_view_difference_by_second.csv", index=False, float_format="%.4f")

    # ---------- per scene ----------
    S["scene"] = ""
    for x in scenes:
        S.loc[(S.t >= x["start_s"]) & (S.t < x["end_s"]), "scene"] = x["scene"]
    sc = []
    for (scn, v, pid), sub in S[S.scene != ""].groupby(["scene", "view", "pid"]):
        d = shares(sub, "soft")
        a = area_at(sub, v)
        for k, c in enumerate(NAMES):
            sc.append(dict(scene=scn, view=v, pid=pid, cls=c, dwell=d[k], area=a[k], bias=d[k] - a[k]))
    sc = pd.DataFrame(sc).groupby(["scene", "view", "cls"])[["dwell", "area", "bias"]].mean().reset_index()
    sc.to_csv(OUT / "objects_by_scene.csv", index=False, float_format="%.4f")

    figures(per, summ, sec, cmp_, sc, S, seg, scenes)


# ======================================================================
def figures(per, summ, sec, cmp_, sc, S, seg, scenes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Helvetica", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    show = [c for c in NAMES if c != "other"]

    # 1. dwell vs area vs bias, per view, per participant dots
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    m = summ[summ["mode"] == "soft"].set_index(["view", "cls"])
    x = np.arange(len(show))
    w = 0.2
    ax = axs[0]
    for j, v in enumerate(VIEWS):
        ax.bar(x + (j - 0.5) * 2 * w - w / 2, [m.loc[(v, c), "area"] for c in show], w,
               color=VCOL[v], alpha=.35, label=f"{VLABEL[v]} — area")
        ax.bar(x + (j - 0.5) * 2 * w + w / 2, [m.loc[(v, c), "dwell"] for c in show], w,
               color=VCOL[v], label=f"{VLABEL[v]} — gaze")
    ax.set_xticks(x, show, rotation=30, ha="right")
    ax.set_ylabel("share")
    ax.set_title("What is on screen (pale) vs what was looked at (solid)", loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax = axs[1]
    pp = per[per["mode"] == "soft"]
    for j, v in enumerate(VIEWS):
        vals = [m.loc[(v, c), "bias"] for c in show]
        ax.bar(x + (j - 0.5) * 0.4, vals, 0.4, color=VCOL[v], label=VLABEL[v])
        for i, c in enumerate(show):
            pts = pp[(pp.view == v) & (pp.cls == c)].bias.values
            ax.scatter(np.full(len(pts), x[i] + (j - 0.5) * 0.4), pts, s=9, color="k", zorder=3, lw=0)
    ax.axhline(0, color="k", lw=.6)
    ax.set_xticks(x, show, rotation=30, ha="right")
    ax.set_ylabel("gaze share − area share")
    ax.set_title("Bias: pulled gaze beyond its size (> 0) · dots = participants", loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "objects_overall.png", dpi=150)
    plt.close(fig)

    # 2. timeline: dwell composition per second, both views, + TV distance
    fig, axs = plt.subplots(3, 1, figsize=(14, 7.2), sharex=True, gridspec_kw={"height_ratios": [1, 1, .8]})
    for ax, v in zip(axs[:2], VIEWS):
        sv = sec[sec.view == v].set_index("sec").reindex(range(240))
        bottom = np.zeros(240)
        for c in NAMES:
            vals = sv[f"dwell_{c}"].fillna(0).values
            ax.bar(range(240), vals, 1, bottom=bottom, color=CCOL[c], label=c, lw=0)
            bottom += vals
        ax.set_ylabel(f"{VLABEL[v]}\ngaze share")
        ax.set_ylim(0, 1)
    axs[0].legend(ncol=11, frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax = axs[2]
    ax.plot(cmp_.index, cmp_.tv_dwell, color="k", lw=1, label="gaze: human vs dog (TV distance)")
    ax.plot(cmp_.index, cmp_.tv_area, color="#999", lw=1, ls="--", label="screen content: human vs dog")
    ax.set_ylabel("difference")
    ax.set_xlabel("seconds into the video")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for a in axs:
        for x_ in scenes:
            a.axvline(x_["start_s"], color="w" if a is not ax else "#ccc", lw=.6)
    for x_ in scenes:
        ax.text((x_["start_s"] + x_["end_s"]) / 2, ax.get_ylim()[1] * .98, x_["scene"], ha="center", va="top", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "objects_timeline.png", dpi=150)
    plt.close(fig)

    # 3. per scene stacked bars
    order = sorted(sc.scene.unique())
    fig, ax = plt.subplots(figsize=(12, 4))
    for i, scn in enumerate(order):
        for j, v in enumerate(VIEWS):
            sub = sc[(sc.scene == scn) & (sc.view == v)].set_index("cls")
            b = 0
            for c in NAMES:
                val = sub.loc[c, "dwell"]
                ax.bar(i + (j - 0.5) * 0.38, val, 0.36, bottom=b, color=CCOL[c], lw=0,
                       label=c if (i == 0 and j == 0) else None)
                b += val
            ax.text(i + (j - 0.5) * 0.38, 1.01, "H" if v == "human" else "D", ha="center", fontsize=7)
    ax.set_xticks(range(len(order)), order)
    ax.set_ylabel("gaze share")
    ax.set_title("Gaze by class per scene · H = human eye height, D = dog eye height", loc="left")
    ax.legend(ncol=11, frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.08))
    fig.tight_layout()
    fig.savefig(OUT / "objects_by_scene.png", dpi=150)
    plt.close(fig)

    # 4. contact sheet: seconds where the views differ most in what was looked at
    top = pick_apart(cmp_, 10, 4)
    pd.DataFrame({"sec": top}).merge(cmp_.reset_index(names="sec"), on="sec").to_csv(
        OUT / "objects_most_different_seconds.csv", index=False, float_format="%.4f")
    fig, axs = plt.subplots(len(top), 2, figsize=(10, 2.95 * len(top)))
    for r, s in enumerate(top):
        for j, v in enumerate(VIEWS):
            ax = axs[r, j]
            img = grab(VIDEO[v], s + 0.5)
            ax.imshow(img, extent=(0, SW, SH, 0))
            gz = load_xy(v, s)
            for pid, (xs, ys) in gz.items():
                ax.plot(xs, ys, "-", color="#09090b", lw=2.2, alpha=.45)
                ax.plot(xs, ys, "-", color=PCOL[pid], lw=1.1, alpha=.95)
                ax.scatter(xs[-1:], ys[-1:], s=18, color=PCOL[pid], edgecolor="k", lw=.6, zorder=3)
            row = cmp_.loc[s]
            ax.set_title(f"{s}–{s + 1} s · {VLABEL[v]} · most looked at: {row['top_' + v]}",
                         fontsize=8, loc="left")
            ax.set_xlim(0, SW)
            ax.set_ylim(SH, 0)
            ax.axis("off")
    from matplotlib.lines import Line2D
    names = {pid: name for pid, name, _, _ in recordings()}
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    fig.legend([Line2D([], [], color=PCOL[p], lw=2.5) for p in sorted(PCOL)],
               [f"{p} {names.get(p, '')}" for p in sorted(PCOL)],
               loc="upper center", ncol=5, frameon=False, fontsize=9,
               title="gaze path in that second, one colour per participant (dot = end)", title_fontsize=8)
    fig.savefig(OUT / "objects_most_different_frames.png", dpi=110)
    plt.close(fig)


_XY = {}


def load_xy(view, s):
    """{pid: (x, y)} gaze within second s, for drawing."""
    if view not in _XY:
        d = {}
        for pid, name, v, path in recordings():
            if v != view:
                continue
            df = pd.read_csv(path, usecols=["t_stim_s", "stim_x", "stim_y", "on_screen", "valid"])
            d[pid] = df[df.valid]
        _XY[view] = d
    out = {}
    for pid, df in _XY[view].items():
        sub = df[(df.t_stim_s >= s) & (df.t_stim_s < s + 1)]
        if len(sub):
            out[pid] = (sub.stim_x.values, sub.stim_y.values)
    return out


def pick_apart(cmp_, n, gap):
    """Top-n seconds by bias gap, at least `gap` s apart."""
    chosen = []
    for s in cmp_.sort_values("bias_gap", ascending=False).index:
        if all(abs(s - c) >= gap for c in chosen):
            chosen.append(int(s))
        if len(chosen) == n:
            break
    return sorted(chosen)


def grab(path, t):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", path, "-frames:v", "1",
                          "-vf", "scale=640:360", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(360, 640, 3)


if __name__ == "__main__":
    main()

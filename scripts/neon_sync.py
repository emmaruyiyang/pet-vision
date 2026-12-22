#!/usr/bin/env python3
"""Attentional synchrony over the whole 240 s video, per view (analysis 3).

For every time bin (1 s, and 0.5 s as a check) each participant's gaze is
averaged to one point; DISPERSION is the mean distance between every pair of
participants' points (stimulus px; also as % of the frame height). Low
dispersion = people looking at the same place at the same moment.

Chance baseline: the same dispersion computed after shifting each
participant's series circularly by an independent random lag (10-230 s), 2000
times. That keeps each person's own gaze statistics (centre bias, how much they
move) and only breaks the timing. Per bin:

    sync_z   = (mean_null - observed) / sd_null      > 0: tighter than chance
    sync_pct = share of shifted pairings that are LESS tight than observed

A bin needs >= 3 participants, each with >= 25% of the bin's samples.

Human vs dog: the two videos share a timeline, so seconds pair up. The mean
paired difference is tested with a sign-flip permutation over 10 s blocks
(neighbouring seconds are not independent). Descriptive, n = 5 per view.

Writes analysis/neon_v1/
    sync_1s.csv, sync_0.5s.csv       per-bin curves, both views
    sync_peaks.csv                   top 10 synchronised moments + 3 lowest 5 s stretches per view
    sync_summary.csv                 overall numbers
    sync_curve.png                   curves with scene bands
    sync_lows.csv                    the 10 least synchronised seconds per view (>= 4 s apart)
    sync_peaks_<view>.png, sync_lows_<view>.png   contact sheets of the top 5

Usage:  .venv/bin/python scripts/neon_sync.py [--light]   (--light: white-ground figures, *_light.png)
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neon_common as nc  # noqa: E402

N_NULL = 2000
RNG = np.random.default_rng(6384)
HZ = 200.0
PCOL = {"P1": "#ff8a80", "P2": "#80d8ff", "P3": "#b9f6ca", "P4": "#ffd180", "P5": "#ea80fc"}


def bin_means(g, b):
    nb = int(round(nc.DUR / b))
    idx = np.floor(g.t.values / b).astype(int)
    ok = (idx >= 0) & (idx < nb)
    idx, x, y = idx[ok], g.x.values[ok], g.y.values[ok]
    n = np.bincount(idx, minlength=nb)
    sx = np.bincount(idx, x, minlength=nb)
    sy = np.bincount(idx, y, minlength=nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my = sx / n, sy / n
    bad = n < 0.25 * HZ * b
    mx[bad] = np.nan
    my[bad] = np.nan
    return mx, my


def dispersion(X, Y):
    """X, Y: (participants, bins) -> mean pairwise distance per bin, NaN if < 3 present."""
    d = []
    for i, j in combinations(range(X.shape[0]), 2):
        d.append(np.hypot(X[i] - X[j], Y[i] - Y[j]))
    d = np.array(d)
    present = np.sum(~np.isnan(X), axis=0)
    with np.errstate(invalid="ignore"):
        m = np.nanmean(d, axis=0)
    m[present < 3] = np.nan
    return m, present


def null_dispersion(X, Y, b):
    nb = X.shape[1]
    lo, hi = int(10 / b), nb - int(10 / b)
    out = np.empty((N_NULL, nb))
    for k in range(N_NULL):
        s = RNG.integers(lo, hi, size=X.shape[0])
        Xs = np.stack([np.roll(X[p], s[p]) for p in range(X.shape[0])])
        Ys = np.stack([np.roll(Y[p], s[p]) for p in range(X.shape[0])])
        out[k], _ = dispersion(Xs, Ys)
    return out


def curves(data, b):
    rows = {}
    for v in nc.VIEWS:
        X, Y = zip(*(bin_means(data[(p, v)], b) for p in nc.PIDS))
        X, Y = np.array(X), np.array(Y)
        d, present = dispersion(X, Y)
        nul = null_dispersion(X, Y, b)
        with np.errstate(invalid="ignore"):
            mu, sd = np.nanmean(nul, 0), np.nanstd(nul, 0)
            z = (mu - d) / sd
            pct = np.nanmean(nul > d[None, :], 0)
        pct[np.isnan(d)] = np.nan
        rows[v] = dict(disp_px=d, null_mean_px=mu, null_sd_px=sd, sync_z=z, sync_pct=pct,
                       n_present=present, X=X, Y=Y)
    t0 = np.arange(len(rows["human"]["disp_px"])) * b
    df = pd.DataFrame({"t_start_s": t0, "t_mid_s": t0 + b / 2})
    df["scene"] = [nc.scene_of(t) for t in df.t_mid_s]
    for v in nc.VIEWS:
        for k in ("disp_px", "null_mean_px", "sync_z", "sync_pct", "n_present"):
            df[f"{v}_{k}"] = rows[v][k]
        df[f"{v}_disp_pctH"] = 100 * rows[v]["disp_px"] / nc.H
    return df, rows


def block_signflip(diff, block, n=20000):
    ok = ~np.isnan(diff)
    blocks = [diff[i:i + block][ok[i:i + block]] for i in range(0, len(diff), block)]
    blocks = [bl for bl in blocks if len(bl)]
    sums = np.array([bl.sum() for bl in blocks])
    cnt = sum(len(bl) for bl in blocks)
    obs = sums.sum() / cnt
    flips = RNG.choice([-1, 1], size=(n, len(sums)))
    nulls = (flips * sums).sum(1) / cnt
    return obs, float(np.mean(np.abs(nulls) >= abs(obs)))


def pick_peaks(z, k=10, sep=5, lowest=False):
    """Top-k bins by z (or bottom-k with lowest=True), at least `sep` bins apart.
    Bins with < 3 participants are already NaN and never picked."""
    order = np.argsort(np.nan_to_num(z, nan=np.inf)) if lowest else np.argsort(-np.nan_to_num(z, nan=-np.inf))
    chosen = []
    for i in order:
        if np.isnan(z[i]):
            break
        if all(abs(i - j) >= sep for j in chosen):
            chosen.append(i)
        if len(chosen) == k:
            break
    return chosen


def pick_lows(z, k=3, win=5):
    r = pd.Series(z).rolling(win, min_periods=4).mean().values  # window ends at i
    order = np.argsort(np.nan_to_num(r, nan=np.inf))
    chosen = []
    for i in order:
        if np.isnan(r[i]):
            break
        if all(abs(i - j) >= win for j in chosen):
            chosen.append(i)
        if len(chosen) == k:
            break
    return [(max(0, i - win + 1), i) for i in chosen]


def main():
    nc.set_theme("--light" in sys.argv)
    nc.OUT.mkdir(exist_ok=True)
    data = nc.load_all()
    df1, rows1 = curves(data, 1.0)
    df5, _ = curves(data, 0.5)
    df1.to_csv(nc.OUT / "sync_1s.csv", index=False, float_format="%.4f")
    df5.to_csv(nc.OUT / "sync_0.5s.csv", index=False, float_format="%.4f")

    # ---- summary ------------------------------------------------------------
    summ = []
    for v in nc.VIEWS:
        d, z, p = df1[f"{v}_disp_px"], df1[f"{v}_sync_z"], df1[f"{v}_sync_pct"]
        summ.append(dict(view=v, bins=int(d.notna().sum()), mean_disp_px=d.mean(),
                         median_disp_px=d.median(), mean_disp_pctH=100 * d.mean() / nc.H,
                         mean_null_px=df1[f"{v}_null_mean_px"].mean(), mean_sync_z=z.mean(),
                         share_bins_pct_ge_95=(p >= 0.95).mean(),
                         corr_1s_vs_05s=np.corrcoef(
                             *pd.concat([z, df5[f"{v}_sync_z"].groupby(df5.t_start_s // 1).mean()
                                         .reset_index(drop=True)], axis=1).dropna().values.T)[0, 1]))
    diff_px = (df1.pet_disp_px - df1.human_disp_px).values
    diff_z = (df1.pet_sync_z - df1.human_sync_z).values
    o1, p1 = block_signflip(diff_px, 10)
    o2, p2 = block_signflip(diff_z, 10)
    summ.append(dict(view="pet - human (paired seconds)", bins=int((~np.isnan(diff_px)).sum()),
                     mean_disp_px=o1, mean_sync_z=o2,
                     share_bins_pct_ge_95=np.nan, mean_null_px=np.nan,
                     notes=f"block sign-flip (10 s): p_disp={p1:.3f}, p_z={p2:.3f}"))
    # per scene, for the record (also used by neon_scenes.py)
    sc = df1.groupby("scene")[[f"{v}_{k}" for v in nc.VIEWS for k in ("disp_px", "sync_z")]].mean()
    sc.to_csv(nc.OUT / "sync_by_scene.csv", float_format="%.3f")
    pd.DataFrame(summ).to_csv(nc.OUT / "sync_summary.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(summ).to_string())
    print(sc.round(2).to_string())

    # ---- peaks --------------------------------------------------------------
    segs = nc.segments()
    what = {s["scene"] + str(s["start_s"]): s["what"] for s in segs}

    def describe(t):
        for s in segs:
            if s["start_s"] <= t < s["end_s"]:
                return s["scene"], s["what"]
        return "", ""

    peaks = []
    for v in nc.VIEWS:
        z = df1[f"{v}_sync_z"].values
        for r, i in enumerate(pick_peaks(z), 1):
            s, w = describe(df1.t_mid_s[i])
            peaks.append(dict(view=v, kind="peak", rank=r, t_start_s=df1.t_start_s[i],
                              t_end_s=df1.t_start_s[i] + 1, sync_z=z[i],
                              disp_px=df1[f"{v}_disp_px"][i], sync_pct=df1[f"{v}_sync_pct"][i],
                              n_present=df1[f"{v}_n_present"][i], scene=s, scene_what=w))
        for r, (a, bb) in enumerate(pick_lows(z), 1):
            s, w = describe(df1.t_mid_s[a])
            peaks.append(dict(view=v, kind="low (5 s)", rank=r, t_start_s=df1.t_start_s[a],
                              t_end_s=df1.t_start_s[bb] + 1, sync_z=np.nanmean(z[a:bb + 1]),
                              disp_px=np.nanmean(df1[f"{v}_disp_px"][a:bb + 1]),
                              sync_pct=np.nanmean(df1[f"{v}_sync_pct"][a:bb + 1]),
                              n_present=np.nan, scene=s, scene_what=w))
    pk = pd.DataFrame(peaks)
    pk.to_csv(nc.OUT / "sync_peaks.csv", index=False, float_format="%.3f")
    lows = []
    for v in nc.VIEWS:
        z = df1[f"{v}_sync_z"].values
        for r, i in enumerate(pick_peaks(z, sep=4, lowest=True), 1):
            s, w = describe(df1.t_mid_s[i])
            lows.append(dict(view=v, kind="least synchronised", rank=r, t_start_s=df1.t_start_s[i],
                             t_end_s=df1.t_start_s[i] + 1, sync_z=z[i],
                             disp_px=df1[f"{v}_disp_px"][i], sync_pct=df1[f"{v}_sync_pct"][i],
                             n_present=df1[f"{v}_n_present"][i], scene=s, scene_what=w))
    lw = pd.DataFrame(lows)
    lw.to_csv(nc.OUT / "sync_lows.csv", index=False, float_format="%.3f")
    print(lw[["view", "rank", "t_start_s", "sync_z", "disp_px", "n_present", "scene"]].to_string())
    print(pk[["view", "kind", "rank", "t_start_s", "t_end_s", "sync_z", "disp_px", "scene"]].to_string())

    # ---- figures ------------------------------------------------------------
    import matplotlib.pyplot as plt
    nc.dark_style()
    fig, axs = plt.subplots(2, 1, figsize=(13, 6.2), sharex=True)
    t = df1.t_mid_s
    for v in nc.VIEWS:
        axs[0].plot(t, df1[f"{v}_disp_pctH"], color=nc.COLOR[v], lw=1.1, label=nc.VIEW_LABEL[v])
        axs[0].plot(t, 100 * df1[f"{v}_null_mean_px"] / nc.H, color=nc.COLOR[v], lw=0.8, ls=(0, (3, 3)),
                    alpha=0.7)
        zs = pd.Series(df1[f"{v}_sync_z"]).rolling(3, center=True, min_periods=1).mean()
        axs[1].plot(t, zs, color=nc.COLOR[v], lw=1.1)
        pv = pk[(pk.view == v) & (pk.kind == "peak")]
        axs[1].scatter(pv.t_start_s + 0.5, pv.sync_z, s=14, color=nc.COLOR[v], zorder=3, edgecolor="none")
    axs[1].axhline(0, color=nc.DIM, lw=0.6)
    axs[1].axhline(1.64, color=nc.DIM, lw=0.5, ls=":")
    for a in axs:
        nc.scene_bands(a, labels=a is axs[0])
        a.set_xlim(0, 240)
    axs[0].set_ylabel("Dispersion between participants\n(% of frame height)")
    axs[0].legend(loc="upper left", ncol=2, fontsize=8)
    axs[0].text(0.995, 0.97, "dashed: chance (time-shifted pairings)", transform=axs[0].transAxes,
                ha="right", va="top", color=nc.DIM, fontsize=7.5)
    axs[1].set_ylabel("Synchrony z (vs chance)\n3 s smoothing; dots = top-10 peaks")
    axs[1].set_xlabel("Seconds into the video")
    fig.suptitle("Attentional synchrony across the 240 s walk — 5 participants per view, 1 s bins",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(nc.OUT / f"sync_curve{nc.SUFFIX}.png", dpi=160)
    plt.close(fig)

    sheets = [(pk[pk.kind == "peak"], "most synchronised", "sync_peaks"),
              (lw, "LEAST synchronised", "sync_lows")]
    for tab, what_, stem in sheets:
      for v in nc.VIEWS:
        pv = tab[tab.view == v].reset_index(drop=True).head(5)
        fig, axs = plt.subplots(1, 5, figsize=(16, 2.6))
        for k, a in enumerate(axs.flat):
            a.axis("off")
            if k >= len(pv):
                continue
            r = pv.iloc[k]
            t0 = float(r.t_start_s)
            img = nc.grab(v, t0 + 0.5)
            sx = img.shape[1] / nc.W
            a.imshow(img)
            for p in nc.PIDS:
                g = data[(p, v)]
                g = g[(g.t >= t0) & (g.t < t0 + 1)]
                if len(g) < 0.25 * HZ:
                    continue
                a.scatter(g.x * sx, g.y * sx, s=1.2, color=PCOL[p], alpha=0.35, lw=0)
                mx, my = g.x.mean() * sx, g.y.mean() * sx
                a.scatter([mx], [my], s=34, facecolor="none", edgecolor="#09090b", lw=2.2)
                a.scatter([mx], [my], s=34, facecolor="none", edgecolor=PCOL[p], lw=1.2)
                a.text(mx + 7, my - 5, p, color=PCOL[p], fontsize=6.5, fontweight="bold")
            a.set_xlim(0, img.shape[1])
            a.set_ylim(img.shape[0], 0)
            a.set_title(f"#{k + 1}  {t0:.0f}–{t0 + 1:.0f} s · scene {r.scene} · z {r.sync_z:.1f}",
                        fontsize=8, color=nc.TEXT, loc="left")
        fig.suptitle(f"{nc.VIEW_LABEL[v]} — the 5 {what_} seconds "
                     f"(dots: each participant's gaze in that second; ring: their mean)",
                     x=0.01, ha="left", fontsize=10, color=nc.COLOR[v])
        fig.tight_layout()
        fig.savefig(nc.OUT / f"{stem}_{v}{nc.SUFFIX}.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()

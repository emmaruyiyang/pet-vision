#!/usr/bin/env python3
"""Do the two views synchronise at the same moments?

Reads analysis/neon_v1/sync_1s.csv and sync_peaks.csv / sync_lows.csv (from
neon_sync.py) and relates the human-view and dog-view synchrony z:

  * r over all 240 seconds (raw and 3 s smoothed), with a p from circular
    time shifts of one curve -- the curves are autocorrelated, so a plain
    Pearson p would be too small;
  * at each view's 10 most / least synchronised seconds, the OTHER view's z
    (mean, and its percentile among all that view's seconds), and how many of
    the 10 fall within +-2 s of one of the other view's 10;
  * r between the two views across the union of the 20 peak (or low) seconds.

Writes analysis/neon_v1/sync_crossview.csv and sync_crossview.png (one dot per
second, human z against dog z, with each view's 10 most / least synchronised
seconds marked), and prints a summary.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

OUT = Path(__file__).resolve().parent.parent / "analysis" / "neon_v1"
rng = np.random.default_rng(0)


def shift_p(a, b, r_obs, n=5000, min_shift=10):
    """Two-sided p for r(a, b) from circular shifts of b by >= min_shift s."""
    L = len(a)
    shifts = rng.integers(min_shift, L - min_shift, n)
    null = np.array([np.corrcoef(a, np.roll(b, s))[0, 1] for s in shifts])
    return float((np.abs(null) >= abs(r_obs)).mean())


def plot(h, p, secs, r):
    import sys
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from neon_common import COLOR, DIM, dark_style
    dark_style()
    fig, ax = plt.subplots(figsize=(6.4, 6.0), dpi=200)
    ax.axhline(0, color="#2a2a30", lw=1); ax.axvline(0, color="#2a2a30", lw=1)
    ax.plot([-3.5, 3], [-3.5, 3], color="#3a3a42", lw=1, ls="--")
    ax.scatter(h, p, s=14, color="#5a5a64", lw=0, label="every second (240)")
    marks = [("peak", "human", "^", "human view: 10 most synchronised"),
             ("peak", "pet", "^", "dog view: 10 most synchronised"),
             ("least synchronised", "human", "v", "human view: 10 least synchronised"),
             ("least synchronised", "pet", "v", "dog view: 10 least synchronised")]
    for kind, v, m, lab in marks:
        t = secs[kind][v]
        ax.scatter(h[t], p[t], s=70, marker=m, color=COLOR[v], edgecolor="#09090b", lw=.6, zorder=3, label=lab)
    ax.set_xlim(-3.5, 3); ax.set_ylim(-3.5, 3); ax.set_aspect("equal")
    ax.set_xlabel("human-view synchrony z"); ax.set_ylabel("dog-view synchrony z")
    ax.set_title(f"Same second, both views: r = {r:.2f}", loc="left", fontsize=11)
    ax.text(2.9, -3.35, "dashed: both views equal", color=DIM, ha="right", fontsize=8)
    ax.legend(loc="upper left", fontsize=7.5, handletextpad=.3)
    fig.tight_layout()
    fig.savefig(OUT / "sync_crossview.png")


def main():
    s = pd.read_csv(OUT / "sync_1s.csv").sort_values("t_start_s").reset_index(drop=True)
    h, p = s.human_sync_z.values, s.pet_sync_z.values
    ok = np.isfinite(h) & np.isfinite(p)
    hs = pd.Series(h).rolling(3, center=True, min_periods=1).mean().values
    ps = pd.Series(p).rolling(3, center=True, min_periods=1).mean().values
    rows = []
    for name, a, b in (("all 240 s, 1 s bins", h, p), ("all 240 s, 3 s smoothed", hs, ps)):
        r = pearsonr(a[ok], b[ok])[0]
        rows.append(dict(set=name, n=int(ok.sum()), pearson_r=r,
                         spearman_rho=spearmanr(a[ok], b[ok])[0], p_shift=shift_p(a[ok], b[ok], r)))

    ev = pd.concat([pd.read_csv(OUT / "sync_peaks.csv"), pd.read_csv(OUT / "sync_lows.csv")])
    ev = ev[ev.kind.isin(["peak", "least synchronised"])]
    z = {"human": h, "pet": p}
    pct = lambda arr, v: float((arr[np.isfinite(arr)] < v).mean())
    secs_all = {}
    for kind in ("peak", "least synchronised"):
        secs = secs_all[kind] = {v: ev[(ev.kind == kind) & (ev.view == v)].t_start_s.astype(int).values for v in ("human", "pet")}
        for v, other in (("human", "pet"), ("pet", "human")):
            oz = z[other][secs[v]]
            near = sum(any(abs(t - u) <= 2 for u in secs[other]) for t in secs[v])
            rows.append(dict(set=f"{kind}: {v}-view top 10 -> {other} z",
                             n=len(secs[v]), own_z_mean=z[v][secs[v]].mean(),
                             other_z_mean=np.nanmean(oz),
                             other_z_pct_mean=np.mean([pct(z[other], x) for x in oz]),
                             within_2s_of_other_top10=near))
        union = np.unique(np.concatenate([secs["human"], secs["pet"]]))
        r = pearsonr(h[union], p[union])
        rows.append(dict(set=f"{kind}: union of both views' top 10", n=len(union),
                         pearson_r=r[0], spearman_rho=spearmanr(h[union], p[union])[0], p_plain=r[1]))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "sync_crossview.csv", index=False, float_format="%.3f")
    plot(h, p, secs_all, rows[0]["pearson_r"])
    pd.set_option("display.width", 220)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()

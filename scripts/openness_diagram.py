#!/usr/bin/env python3
"""The side elevation of what the two measures count, one panel per viewpoint.

Pairs with openness_plan.py, which shows the same thresholds from above. The
two panels share an x axis on purpose: the strip between 4.5 m and 16 m is
grey in the top panel and blue in the bottom one, which is the whole point --
the same ground, at the same instant, counted as open by one viewpoint and
not by the other.

  sky share  = the sky band alone. Segmentation only, no depth model.
  openness   = that band plus any ground beyond 10 x the camera's own height.

NOT A SKY VIEW FACTOR. A fisheye SVF integrates sky over the whole upper
hemisphere, weighted by solid angle. This counts raw pixels of a forward 90
degree rectilinear frame, and openness adds a depth term on top. The numbers
are not comparable to the SVF literature.

Nothing here models occlusion: every pixel carries its own distance, and no
object blocks another. There is deliberately no obstacle drawn.

The plan panel on the right is the orthogonal view of the same thing: the
forward 90 degree wedge seen from above, with the two thresholds as arcs. It
carries the one fact a section cannot -- that the field is a wedge and not a
hemisphere, which is why neither measure is a sky view factor.

Writes analysis/aoi/24_openness_diagram.png.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle, Wedge  # noqa: E402

from aoi_plots import AOI_DIR, INK, MUTED, HUMAN, DOG  # noqa: E402

XMAX, YMAX = 22.0, 6.4
SKYLINE = 4.3
VIEWS = [("human", 1.60, 16.0, 11.0, HUMAN), ("dog", 0.45, 4.5, 6.0, DOG)]
#  the frame is 1280x720 at focal 640, so its top and bottom rows sit at
#  +-arctan(360/640) = +-29.36 degrees. Every row in between has its own
#  angle; the ray drawn with theta is just one of them.
ELEV = np.degrees(np.arctan(360 / 640))
TAN_E = 360 / 640
NEAR, OPEN, SKY = "#d8d2c8", "#e4edf2", "#cfe3f2"
BAND = 0.5


def panel(ax, name, h, thr, x0, colour, lead):
    ax.add_patch(Rectangle((0, SKYLINE), XMAX, YMAX - SKYLINE, color=SKY, lw=0))
    ax.plot([0, XMAX], [SKYLINE, SKYLINE], color="#8fb0c6", lw=0.9,
            ls=(0, (6, 4)))
    ax.annotate("sky" + (" — counted by both measures; sky share counts "
                         "nothing else" if lead else ""),
                xy=(0.4, YMAX - 0.3), va="top", color="#3d6b8e", fontsize=9)
    if lead:
        ax.annotate("skyline — buildings, trees, whatever ends the view",
                    xy=(0.4, SKYLINE - 0.22), va="top", color="#3d6b8e",
                    fontsize=8.5)

    ax.add_patch(Rectangle((0, -BAND), thr, BAND, color=NEAR, lw=0))
    ax.add_patch(Rectangle((thr, -BAND), XMAX - thr, BAND, color=OPEN, lw=0))
    ax.plot([0, XMAX], [0, 0], color=INK, lw=1.4)

    ax.plot([0, 0], [0, h], color=colour, lw=2.2)
    ax.plot([0], [h], marker="o", ms=9, color=colour, zorder=6)
    ax.annotate(f"{h:.2f} m", xy=(-0.5, h / 2), ha="right", va="center",
                color=colour, fontsize=9)

    ax.plot([thr, thr], [-BAND - 0.1, 3.2], color=colour, lw=1.4,
            ls=(0, (5, 4)))
    ax.annotate(f"10 × camera height = {thr:.1f} m",
                xy=(thr + 0.35, 3.4), va="center", color=colour, fontsize=9.5)

    ax.annotate("not open", xy=(thr / 2, -0.72), ha="center", va="top",
                color="#6b6253", fontsize=9)
    ax.annotate("openness counts this ground", xy=((thr + XMAX) / 2, -0.72),
                ha="center", va="top", color="#3d6b8e", fontsize=9)

    #  the two frame edges, drawn as short stubs so the drawn ray reads as
    #  one row among many without slicing through every label above it
    #  short enough in the dog panel that the label clears its 4.5 m line
    stub = 3.2 if lead else 2.1
    ax.plot([0, stub], [h, h + stub * TAN_E], color=MUTED, lw=1.0)
    #  the dog panel's threshold line sits at 4.5 m, right where the long
    #  version of this label would run, so it gets the short one
    ax.annotate(f"+{ELEV:.1f}\u00b0  top row of the frame" if lead
                else f"+{ELEV:.1f}\u00b0",
                xy=(stub + 0.25, h + stub * TAN_E), va="center", color=MUTED,
                fontsize=8.5)

    #  the bottom row lands on the nearest visible ground, h / tan(29.4 deg).
    #  This is the one number in the depth chain pure geometry can check.
    x_near = h / TAN_E
    ax.plot([0, x_near], [h, 0], color=MUTED, lw=1.0)
    ax.plot([x_near, x_near], [0, -BAND - 0.75], color=MUTED, lw=0.8)
    ax.annotate(f"\u2212{ELEV:.1f}\u00b0  bottom row \u2192 nearest visible "
                f"ground, {x_near:.2f} m",
                xy=(x_near + 0.3, -1.45), va="center", color=MUTED,
                fontsize=8.5)

    #  one row in between: this is the ray the depth model reports d along
    ax.plot([0, x0], [h, 0], color=INK, lw=1.3)
    ax.plot([0, x0 + 1.4], [h, h], color=MUTED, lw=0.8, ls=(0, (2, 3)))
    ax.annotate("\u03b8", xy=(x0 * 0.16, h * 0.8), color=INK, fontsize=10,
                va="top")
    ax.annotate("d", xy=(x0 * 0.58, h * 0.36), color=INK, fontsize=10)
    ax.annotate("", xy=(x0, -2.3), xytext=(0, -2.3),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9))
    ax.annotate("d \u00b7 cos \u03b8, the horizontal distance the threshold "
                "is applied to",
                xy=(x0 + 0.4, -2.3), va="center", color=INK, fontsize=9)

    ax.set_xlim(-4.2, XMAX + 0.4)
    ax.set_ylim(-3.0, YMAX)
    ax.set_yticks([])
    ax.set_xticks(np.arange(0, XMAX + 1, 5))
    ax.tick_params(colors=MUTED, labelsize=8)
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.set_title(f"{name} · camera at {h:.2f} m", color=colour,
                 fontsize=11, loc="left")


def plan(ax):
    """The orthogonal view: the forward wedge and the two thresholds, from above."""
    rmax = 22.0
    t1, t2 = 90 - 90 / 2, 90 + 90 / 2
    ax.add_patch(Wedge((0, 0), rmax, t1, t2, facecolor=OPEN, lw=0))
    ax.add_patch(Wedge((0, 0), 16.0, t1, t2, facecolor="#f0d9c4", lw=0))
    ax.add_patch(Wedge((0, 0), 4.5, t1, t2, facecolor=NEAR, lw=0))

    for r, label, colour in ((4.5, "dog \u00b7 4.5 m", DOG),
                             (16.0, "human \u00b7 16.0 m", HUMAN)):
        a = np.radians(np.linspace(t1, t2, 200))
        ax.plot(r * np.cos(a), r * np.sin(a), color=colour, lw=1.8)
        edge = r / np.sqrt(2)
        ax.plot([-edge - 0.9, -edge], [edge, edge], color=colour, lw=0.7)
        ax.annotate(label, xy=(-edge - 1.2, edge), ha="right", va="center",
                    color=colour, fontsize=9)

    for t in (t1, t2):
        a = np.radians(t)
        ax.plot([0, rmax * np.cos(a)], [0, rmax * np.sin(a)], color=INK,
                lw=1.0)
    ax.plot([0], [0], marker="o", ms=9, color=INK, zorder=5)
    ax.annotate("camera", xy=(0, -1.1), ha="center", va="top", color=INK,
                fontsize=9)

    ax.annotate("neither", xy=(0, 1.7), ha="center", color="#6b6253",
                fontsize=9)
    ax.annotate("dog only", xy=(0, 9.4), ha="center", color="#9c5a28",
                fontsize=9.5)
    ax.annotate("both", xy=(0, 19.0), ha="center", color="#3d6b8e",
                fontsize=9.5)

    ax.set_aspect("equal")
    ax.set_xlim(-21.5, 19.0)
    ax.set_ylim(-4.4, 23.0)
    ax.axis("off")
    ax.set_title("from above \u00b7 the forward 90\u00b0 field", color=INK,
                 fontsize=11, loc="left")


def main():
    fig = plt.figure(figsize=(15.4, 7.6), dpi=160)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1], wspace=0.04,
                          hspace=0.30)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])]
    axes[0].sharex(axes[1])
    for i, (ax, (name, h, thr, x0, colour)) in enumerate(zip(axes, VIEWS)):
        panel(ax, name, h, thr, x0, colour, lead=(i == 0))
    axes[0].tick_params(labelbottom=False)
    axes[-1].set_xlabel("horizontal distance from the camera (m)",
                        color=MUTED, fontsize=9)
    plan(fig.add_subplot(gs[:, 1]))

    fig.suptitle("What the two measures count: in section, and from above",
                 color=INK, fontsize=12.5, y=0.975)
    fig.text(0.5, 0.022,
             "Left, in section: the ground between 4.5 m and 16 m is \"not "
             "open\" in the upper row and \"open\" in the lower one \u2014 the "
             "same ground, the same instant, counted differently. Heights are "
             "exaggerated; horizontal distances are to scale.\nThe grey lines "
             "are the frame's top and bottom rows at \u00b129.4\u00b0; the "
             "bottom one lands on the nearest visible ground, h / tan 29.4\u00b0. "
             "Right, from above: the same two thresholds as arcs, and the "
             "90\u00b0 wedge that makes neither measure a sky view factor.\n"
             "Nothing here models occlusion, so no obstacle is drawn.",
             ha="center", va="top", color=MUTED, fontsize=8.5, linespacing=1.6)
    fig.subplots_adjust(top=0.90, bottom=0.16, left=0.04, right=0.98)
    out = AOI_DIR / "24_openness_diagram.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"-> {out}")


if __name__ == "__main__":
    main()

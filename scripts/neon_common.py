"""Shared loading and drawing helpers for the Neon version1 analyses.

Used by neon_sync.py, neon_scenes.py and neon_gaze_height.py. Gaze comes from
data/pupil_eye_tracking/version1_processed/<label>/gaze.csv (written by
neon_v1_preprocess.py); only valid, on-screen samples are kept. Coordinates are
stimulus pixels, 1920x1080; t is seconds into the 240 s stimulus video, which
the human-height and dog-height videos share.
"""

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "pupil_eye_tracking" / "version1_processed"
OUT = ROOT / "analysis" / "neon_v1"
SCENE_DIR = ROOT / "data" / "questionnaire" / "scene_board"
FRAMES = ROOT / "data" / "questionnaire" / "scene_frames"
# The two stimuli, copied from the KINGSTON drive into data/stimulus_video/ (git-ignored).
VIDEO = {"human": ROOT / "data" / "stimulus_video" / "human-vision-169.mp4",
         "pet": ROOT / "data" / "stimulus_video" / "pet-vision-169.mp4"}

W, H = 1920, 1080
DUR = 240.0
VIEWS = ("human", "pet")
VIEW_LABEL = {"human": "Human eye height (1.6 m)", "pet": "Dog eye height (0.45 m)"}
VIEW_SHORT = {"human": "Human", "pet": "Dog"}
COLOR = {"human": "#8fb8d8", "pet": "#d8a657"}
PIDS = ("P1", "P2", "P3", "P4", "P5")
NAMES = {"P1": "ruyi", "P2": "lucas", "P3": "haihang", "P4": "shawn", "P5": "Jonathan"}
# representative frame (seconds) per scene, from the interview summary table
SCENE_FRAME = {"A": 52, "B": 20, "C": 66, "D": {"human": 88, "pet": 85},
               "E": 104, "F": 112, "G": 140, "H": 190}

BG, PANEL, TEXT, DIM = "#09090b", "#0e0e11", "#e8e8ea", "#75757e"
EDGE = "#2a2a30"
BAND = ("white", 0.035)   # colour, alpha of the alternating scene bands
SUFFIX = ""               # added to figure file names; "_light" in the light theme


def set_theme(light):
    """Light theme (white ground, dark text) for slides; figures get the "_light" suffix."""
    global BG, PANEL, TEXT, DIM, COLOR, EDGE, BAND, SUFFIX
    if light:
        BG, PANEL, TEXT, DIM = "#ffffff", "#ffffff", "#111111", "#5a5a5a"
        COLOR = {"human": "#2f6fa8", "pet": "#c27c0e"}
        EDGE, BAND, SUFFIX = "#bdbdbd", ("#000000", 0.045), "_light"


def label(pid, view):
    return f"{pid}_{NAMES[pid]}_{view}"


def load_gaze(pid, view):
    """Valid on-screen gaze: DataFrame with t, x, y."""
    d = pd.read_csv(PROC / label(pid, view) / "gaze.csv",
                    usecols=["t_stim_s", "stim_x", "stim_y", "on_screen", "valid"])
    d = d[d.valid & d.on_screen & d.t_stim_s.between(0, DUR)]
    return pd.DataFrame({"t": d.t_stim_s.values, "x": d.stim_x.values, "y": d.stim_y.values})


def load_all():
    return {(p, v): load_gaze(p, v) for v in VIEWS for p in PIDS}


def segments():
    return json.loads((SCENE_DIR / "segments.json").read_text())


def scene_of(t):
    for s in segments():
        if s["start_s"] <= t < s["end_s"]:
            return s["scene"]
    return ""


def heat(x, y, gw=192, gh=108, sigma_px=60.0, weight_each=True):
    """Gaussian density on a gw x gh grid (sigma in stimulus px). Sums to 1."""
    hist, _, _ = np.histogram2d(y, x, bins=[gh, gw], range=[[0, H], [0, W]])
    m = gaussian_filter(hist.astype(np.float64), sigma_px / (W / gw), mode="constant")
    s = m.sum()
    return m / s if s > 0 else m


def grab(view, t, width=640):
    """One RGB frame of the stimulus video at t seconds, resized to `width`."""
    h = int(round(width * 9 / 16))
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(VIDEO[view]), "-frames:v", "1",
         "-vf", f"scale={width}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(h, width, 3)


def scene_frame(scene, view):
    s = SCENE_FRAME[scene]
    s = s[view] if isinstance(s, dict) else s
    from PIL import Image
    return np.asarray(Image.open(FRAMES / f"{view}_{s:03d}.jpg").convert("RGB")), s


def dark_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
        "text.color": TEXT, "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
        "axes.edgecolor": EDGE, "axes.titlecolor": TEXT, "font.size": 9,
        "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    })


def scene_bands(ax, ymin=0, ymax=1, labels=True):
    """Alternating grey bands for the scene stretches, letters on top."""
    for i, s in enumerate(segments()):
        ax.axvspan(s["start_s"], s["end_s"], color=BAND[0], alpha=BAND[1] if i % 2 else 0.0, lw=0)
        if labels:
            ax.text((s["start_s"] + s["end_s"]) / 2, 1.0, s["scene"], transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", color=DIM, fontsize=8)

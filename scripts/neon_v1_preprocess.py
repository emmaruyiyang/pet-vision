#!/usr/bin/env python3
"""Eye-tracking session v1 (2026-12-14): trim, map to the stimulus, recalibrate.

Five participants each watched two 4-minute videos on a laptop with four
AprilTags (tag36h11, IDs 20-23) taped to the bezel corners:

    pet-vision-169.mp4     the walk from dog height     (1920x1080, 50 fps, 240.04 s)
    human-vision-169.mp4   the same walk from eye height (1920x1080, 60 fps, 240.03 s)

The Neon recordings carry no events, so everything is read from the picture.

STAGES (run in order; each caches what the next one reads)

  scan     Detect the tags on every scene frame, undistort their corners with
           the recording's own calibration.bin, and fit one homography per
           frame into a "marker space" fixed to the laptop lid. Also keep a
           10 Hz thumbnail of the lid warped into that space.
  match    Correlate the screen thumbnails with both stimuli over every
           candidate start time. The best (video, start) pair says which
           video was playing and when the participant pressed play.
  surface  Refine the video area's four corners in marker space by
           maximising the same correlation, so the mapping into stimulus
           pixels is fitted to the picture rather than guessed.
  tagcal   Post-hoc offset correction from known targets. Before playback in
           his second recording, shawn looked at each of the four tags in
           turn. Each fixation on a tag gives (tag centre - gaze) in raw
           scene pixels; the offset is the mean of the four per-tag medians.
           Written to applied_offsets.json and used for BOTH of his
           recordings, as the Companion app keeps one offset per wearer.
  screenfit  Fallback when no known target was looked at (lucas; ruyi's pet
           recording). The viewer was watching the video, so the vertical
           offset is the one that puts the most valid gaze inside the video
           area: per recording, or the mean of both (see SCREEN_FIT). Horizontal is left at 0: the on-screen
           share barely depends on it. On shawn this recovers dy +88 against
           +100 from his tags. Faces in the post-video conversation were tried
           first and rejected: gaze sat ~270 px below the face, which pushes
           91-96% of screen gaze off the top, so his error depends on gaze
           direction and a face calibration does not carry over to the screen.
  map      Gaze (200 Hz) and fixations -> stimulus pixels, trimmed to
           [start, start + 240 s]. Applies applied_offsets.json first.
  offsets  Diagnostic. For every recording, the constant scene-camera offset
           that best lines its gaze up with the other participants' gaze on
           the same stimulus frame. It cannot replace tagcal: it pulls
           everyone toward the group and the group itself is uncalibrated.

Outputs: data/pupil_eye_tracking/version1_processed/
    recordings.csv                     one row per recording: who, which video, start
    tag_calibration.csv / .png         shawn's tag fixations and the offset from them
    screen_fit.csv                     lucas's on-screen share per vertical offset
    applied_offsets.json               offsets added to raw gaze before mapping
    offsets.csv                        group-consensus offsets (diagnostic)
    <P#_name_video>/gaze.csv           per gaze sample, trimmed
    <P#_name_video>/fixations.csv      per fixation, trimmed
    <P#_name_video>/blinks.csv         trimmed
    <P#_name_video>/qc.png             scene frames with the fitted screen and gaze
    _cache/                            scan results and thumbnails

Usage
-----
    .venv/bin/python scripts/neon_v1_preprocess.py all
    .venv/bin/python scripts/neon_v1_preprocess.py map offsets
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "pupil_eye_tracking" / "version1"
OUT = ROOT / "data" / "pupil_eye_tracking" / "version1_processed"
CACHE = OUT / "_cache"
STIM_DIR = ROOT / "data" / "stimulus_video"   # copied from the KINGSTON drive; git-ignored
STIMULI = {"pet": "pet-vision-169.mp4", "human": "human-vision-169.mp4"}
STIM_W, STIM_H, CLIP_S = 1920, 1080, 240.0

# Participant order = recording order on the day.
PARTICIPANTS = ["ruyi", "lucas", "haihang", "shawn", "Jonathan"]

# Scene-camera pixel offsets added to raw gaze before mapping, like the
# Companion app's offset correction. Written by `tagcal` and `screenfit`.
#
# An offset set IN THE APP (info.json "gaze_offset"; Jonathan's is
# 185.7, -53.6) is already inside "gaze ps1.raw" and must not be added again:
# Neon Player starts its own offset at 0 and never reads info.json's, the
# Pupil Labs reader adds it only to fixations from apps older than 2.9.31,
# and adding it to Jonathan's gaze pushes 32-67% of it off the screen's
# right edge (as recorded: 95-97% on screen).
OFFSETS = {}            # {label or participant: (dx, dy)}, fallback if no file
OFFSETS_FILE = OUT / "applied_offsets.json"

# Tag-fixation calibrations: participant -> (recording, window start, end) in
# seconds from recording start. shawn looked at tags 20, 21, 22, 23, then
# 22, 23, 20 between 0.8 and 7.6 s, before pressing play at 13.25 s.
TAG_CAL = {"shawn": ("2026-12-14-07-27-11", 0.8, 7.6)}

# Recordings corrected by the screen fit (vertical only); see `screenfit`.
# participant -> None: one offset for the wearer, the mean of both recordings
#                      (lucas: both recordings agree, -95 and -115)
# participant -> (stimulus, ...): an offset for each named recording only
#                      (ruyi: pet needs +90, human only +30, within Neon's
#                      uncorrected accuracy, so the headset likely moved
#                      between her two recordings and only pet is corrected)
SCREEN_FIT = {"lucas": None, "ruyi": ("pet",)}

# Marker space: tag centres pinned to a 1200x900 canvas.
CAN = {22: (100, 100), 23: (1100, 100), 21: (100, 800), 20: (1100, 800)}
CAN_W, CAN_H = 1200, 900
TH_S = 5                                  # thumbnail = marker space / 5
TW, TH = CAN_W // TH_S, CAN_H // TH_S
THUMB_STEP = 3                            # every 3rd scene frame = 10 Hz
# Video area in marker space, first guess (refined by `surface`).
QUAD0 = np.float32([[172, 127], [1025, 127], [1025, 783], [172, 783]])
FW, FH = 64, 36                           # correlation feature size

CAL_DT = np.dtype([("version", "u1"), ("serial", "6S1"),
                   ("K", "(3,3)d"), ("D", "8d"), ("E", "(4,4)d"),
                   ("rK", "(3,3)d"), ("rD", "8d"), ("rE", "(4,4)d"),
                   ("lK", "(3,3)d"), ("lD", "8d"), ("lE", "(4,4)d"), ("crc", "u4")])
FIX_DT = np.dtype([("event_type", "<i4"), ("start", "<i8"), ("end", "<i8"),
                   ("sx", "<f4"), ("sy", "<f4"), ("ex", "<f4"), ("ey", "<f4"),
                   ("mx", "<f4"), ("my", "<f4"), ("amp_px", "<f4"), ("amp_deg", "<f4"),
                   ("mean_vel", "<f4"), ("max_vel", "<f4")])
BLINK_DT = np.dtype([("event_type", "<i4"), ("start", "<i8"), ("end", "<i8")])


# --------------------------------------------------------------------------- io

def recordings():
    return sorted(p for p in RAW.iterdir() if p.is_dir() and (p / "info.json").exists())


def rec_id(rec):
    """The timestamp the Companion app gave the recording; survives renames."""
    return rec.name[-19:]


def wearer(rec):
    return json.loads((rec / "wearer.json").read_text())["name"].strip()


def calib(rec):
    c = np.frombuffer((rec / "calibration.bin").read_bytes(), CAL_DT)[0]
    return c["K"].copy(), c["D"].copy()


def scene_times(rec):
    return np.fromfile(rec / "Neon Scene Camera v1 ps1.time", "<i8")


def load_gaze(rec):
    xy = np.fromfile(rec / "gaze ps1.raw", "<f4").reshape(-1, 2).astype(np.float64)
    t = np.fromfile(rec / "gaze ps1.time", "<i8")
    return t, xy


def undistort(xy, K, D):
    return cv2.undistortPoints(xy.reshape(-1, 1, 2).astype(np.float64), K, D, P=K).reshape(-1, 2)


def distort(xy, K, D):
    n = np.c_[(xy[:, 0] - K[0, 2]) / K[0, 0], (xy[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(xy))]
    p, _ = cv2.projectPoints(n.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
    return p.reshape(-1, 2)


def apply_h(H, xy):
    p = np.c_[xy, np.ones(len(xy))] @ H.T
    return p[:, :2] / p[:, 2:3]


def feat(gray):
    g = cv2.resize(gray.astype(np.float32), (FW, FH), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (3, 3), 0).ravel()
    g -= g.mean()
    n = np.linalg.norm(g)
    return g / n if n > 1e-6 else g * 0


# ------------------------------------------------------------------------- scan

def _detector():
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
                                   cv2.aruco.DetectorParameters())


def _thumb(frame, H, K, D):
    """Warp a raw (distorted) scene frame into the marker-space thumbnail."""
    Hs = np.diag([1 / TH_S, 1 / TH_S, 1.0]) @ H
    gx, gy = np.meshgrid(np.arange(TW, dtype=np.float64), np.arange(TH, dtype=np.float64))
    und = apply_h(np.linalg.inv(Hs), np.c_[gx.ravel(), gy.ravel()])
    d = distort(und, K, D).reshape(TH, TW, 2).astype(np.float32)
    return cv2.remap(frame, d[..., 0], d[..., 1], cv2.INTER_LINEAR)


def scan_one(rec):
    rid = rec_id(rec)
    K, D = calib(rec)
    ts = scene_times(rec)
    det = _detector()
    cap = cv2.VideoCapture(str(rec / "Neon Scene Camera v1 ps1.mp4"))
    corners = np.full((len(ts), 4, 4, 2), np.nan)      # frame, tag(20..23), corner, xy (undistorted)
    i = -1
    while True:
        if not cap.grab():
            break
        i += 1
        if i >= len(ts):
            break
        ok, fr = cap.retrieve()
        c, ids, _ = det.detectMarkers(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
        if ids is None:
            continue
        for cc, m in zip(c, ids.ravel()):
            if int(m) in CAN:
                corners[i, int(m) - 20] = undistort(cc.reshape(4, 2), K, D)
    cap.release()
    n_tags = (~np.isnan(corners[:, :, 0, 0])).sum(1)

    # Marker model: each tag's corners in marker space, median over 4-tag frames.
    full = np.where(n_tags == 4)[0]
    dst_c = np.float32([CAN[20 + k] for k in range(4)])
    model = []
    for f in full[:: max(1, len(full) // 400)]:
        Hc, _ = cv2.findHomography(corners[f].mean(1).astype(np.float32), dst_c)
        model.append(apply_h(Hc, corners[f].reshape(-1, 2)).reshape(4, 4, 2))
    model = np.median(np.array(model), 0)

    # Per-frame homography: undistorted scene px -> marker space, from >= 2 tags.
    H = np.full((len(ts), 3, 3), np.nan)
    err = np.full(len(ts), np.nan)
    for f in np.where(n_tags >= 2)[0]:
        vis = ~np.isnan(corners[f, :, 0, 0])
        src = corners[f, vis].reshape(-1, 2)
        dst = model[vis].reshape(-1, 2)
        h, _ = cv2.findHomography(src, dst)
        if h is None:
            continue
        H[f] = h
        err[f] = np.sqrt(np.mean(np.sum((apply_h(h, src) - dst) ** 2, 1)))

    # 10 Hz thumbnails of the lid in marker space.
    cap = cv2.VideoCapture(str(rec / "Neon Scene Camera v1 ps1.mp4"))
    thumbs, tidx = [], []
    i = -1
    while True:
        if not cap.grab():
            break
        i += 1
        if i >= len(ts):
            break
        if i % THUMB_STEP or n_tags[i] < 3:
            continue
        ok, fr = cap.retrieve()
        thumbs.append(_thumb(fr, H[i], K, D))
        tidx.append(i)
    cap.release()
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / f"{rid}.scan.npz", ts=ts, n_tags=n_tags, H=H, err=err,
                        model=model, thumbs=np.array(thumbs), tidx=np.array(tidx))
    return f"{rid} {wearer(rec)}: {len(ts)} frames, >=3 tags {np.mean(n_tags >= 3):.1%}, " \
           f"2 tags {np.mean(n_tags == 2):.1%}, fit rms {np.nanmedian(err):.2f} px"


def stage_scan():
    with ProcessPoolExecutor(5) as ex:
        for line in ex.map(scan_one, recordings()):
            print(line, flush=True)


# ------------------------------------------------------------------------ match

def stim_features():
    """Stimulus frames at 30 fps as correlation features (cached)."""
    out = {}
    for key, fn in STIMULI.items():
        cache = CACHE / f"stim_{key}.npy"
        if not cache.exists():
            import subprocess
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(STIM_DIR / fn), "-vf",
                                  f"fps=30,scale={FW * 2}:{FH * 2}:flags=area", "-f", "rawvideo",
                                  "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
            fr = np.frombuffer(raw, np.uint8).reshape(-1, FH * 2, FW * 2)
            np.save(cache, np.stack([feat(f) for f in fr]).astype(np.float32))
        out[key] = np.load(cache)
    return out


def screen_feats(thumbs, quad):
    """Warp the video area of each marker-space thumbnail to a feature vector."""
    q = (quad / TH_S).astype(np.float32)
    M = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [FW * 2, 0], [FW * 2, FH * 2], [0, FH * 2]]))
    return np.stack([feat(cv2.cvtColor(cv2.warpPerspective(t, M, (FW * 2, FH * 2)), cv2.COLOR_BGR2GRAY))
                     for t in thumbs]).astype(np.float32)


def ncc_curve(F, t, SF, taus):
    out = np.full(len(taus), np.nan)
    for j, tau in enumerate(taus):
        si = np.round((t - tau) * 30).astype(int)
        m = (si >= 0) & (si < len(SF))
        if m.sum() >= 0.8 * CLIP_S * 10 * 0.8:
            out[j] = np.mean(np.einsum("ij,ij->i", F[m], SF[si[m]]))
    return out


def match_one(args):
    rec, quad = args
    rid = rec_id(rec)
    d = np.load(CACHE / f"{rid}.scan.npz")
    ts, tidx = d["ts"], d["tidx"]
    t = (ts[tidx] - ts[0]) / 1e9
    F = screen_feats(d["thumbs"], quad)
    SFs = stim_features()
    res = {}
    for key, SF in SFs.items():
        coarse = np.arange(-2, t[-1] - CLIP_S * 0.8, 0.2)
        c = ncc_curve(F, t, SF, coarse)
        j = int(np.nanargmax(c))
        fine = np.arange(coarse[j] - 0.3, coarse[j] + 0.3, 1 / 60)
        cf = ncc_curve(F, t, SF, fine)
        k = int(np.nanargmax(cf))
        res[key] = (float(cf[k]), float(fine[k]), float(np.nanmedian(c)))
    return rid, res


def stage_match():
    rows = []
    stim_features()
    recs = recordings()
    with ProcessPoolExecutor(5) as ex:
        results = dict(ex.map(match_one, [(r, QUAD0) for r in recs]))
    for rec in recs:
        rid = rec_id(rec)
        res = results[rid]
        best = max(res, key=lambda k: res[k][0])
        other = [k for k in res if k != best][0]
        ts = scene_times(rec)
        rows.append(dict(recording=rid, participant=wearer(rec), stimulus=best,
                         start_s=round(res[best][1], 3),
                         start_ns=int(ts[0] + res[best][1] * 1e9),
                         ncc=round(res[best][0], 3), ncc_other_video=round(res[other][0], 3),
                         ncc_chance=round(res[best][2], 3),
                         rec_length_s=round((ts[-1] - ts[0]) / 1e9, 1)))
    df = pd.DataFrame(rows)
    df["pid"] = df.participant.map({p: f"P{i + 1}" for i, p in enumerate(PARTICIPANTS)})
    df["order"] = df.groupby("participant").start_ns.rank().astype(int)
    df["label"] = df.pid + "_" + df.participant + "_" + df.stimulus
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "recordings.csv", index=False)
    print(df.to_string(index=False))


# ---------------------------------------------------------------------- surface

def surface_one(args):
    from scipy.optimize import minimize
    rid, stim, start_s = args
    d = np.load(CACHE / f"{rid}.scan.npz")
    ts, tidx = d["ts"], d["tidx"]
    t = (ts[tidx] - ts[0]) / 1e9 - start_s
    keep = (t > 2) & (t < CLIP_S - 2)
    sel = np.where(keep)[0][:: max(1, keep.sum() // 300)]
    thumbs, t = d["thumbs"][sel], t[sel]
    SF = stim_features()[stim]
    si = np.clip(np.round(t * 30).astype(int), 0, len(SF) - 1)
    S = SF[si]

    def score(p):
        F = screen_feats(thumbs, p.reshape(4, 2).astype(np.float32))
        return -np.mean(np.einsum("ij,ij->i", F, S))

    p0 = QUAD0.ravel().astype(np.float64)
    r = minimize(score, p0, method="Nelder-Mead",
                 options=dict(initial_simplex=p0 + np.vstack([np.zeros(8), np.eye(8) * 15]),
                              xatol=0.5, fatol=1e-5, maxiter=1500))
    return rid, r.x.reshape(4, 2), -score(p0), -r.fun


def stage_surface():
    df = pd.read_csv(OUT / "recordings.csv")
    with ProcessPoolExecutor(5) as ex:
        res = list(ex.map(surface_one, zip(df.recording, df.stimulus, df.start_s)))
    quads = {}
    for rid, q, s0, s1 in res:
        quads[rid] = q.round(2).tolist()
        print(f"{rid}: ncc {s0:.3f} -> {s1:.3f}  corners {np.round(q).astype(int).tolist()}")
    (OUT / "surfaces.json").write_text(json.dumps(quads, indent=1))
    # re-time against the refined surface
    with ProcessPoolExecutor(5) as ex:
        rematch = dict(ex.map(match_one, [(RAW_BY_ID()[r], np.float32(quads[r])) for r in df.recording]))
    for i, r in df.iterrows():
        best = rematch[r.recording][r.stimulus]
        df.loc[i, "start_s"] = round(best[1], 3)
        df.loc[i, "ncc"] = round(best[0], 3)
        df.loc[i, "start_ns"] = int(scene_times(RAW_BY_ID()[r.recording])[0] + best[1] * 1e9)
    df.to_csv(OUT / "recordings.csv", index=False)
    print(df[["label", "recording", "start_s", "ncc"]].to_string(index=False))


def RAW_BY_ID():
    return {rec_id(r): r for r in recordings()}


# -------------------------------------------------------------------------- map

def screen_h(quad):
    return cv2.getPerspectiveTransform(np.float32(quad),
                                       np.float32([[0, 0], [STIM_W, 0], [STIM_W, STIM_H], [0, STIM_H]]))


def map_one(args):
    rid, label, participant, start_ns, quad, offset = args
    rec = RAW_BY_ID()[rid]
    K, D = calib(rec)
    d = np.load(CACHE / f"{rid}.scan.npz")
    ts_scene, Hf, n_tags = d["ts"], d["H"], d["n_tags"]
    Hs = screen_h(quad)
    end_ns = start_ns + int(CLIP_S * 1e9)

    t, xy = load_gaze(rec)
    keep = (t >= start_ns) & (t < end_ns)
    t, xy = t[keep], xy[keep]
    xy_c = xy + np.asarray(offset, float)
    und = undistort(xy_c, K, D)
    fi = np.clip(np.searchsorted(ts_scene, t), 1, len(ts_scene) - 1)
    fi = np.where(np.abs(ts_scene[fi - 1] - t) < np.abs(ts_scene[fi] - t), fi - 1, fi)
    stim = np.full((len(t), 2), np.nan)
    ok = ~np.isnan(Hf[fi, 0, 0])
    for f in np.unique(fi[ok]):
        m = fi == f
        stim[m] = apply_h(Hs @ Hf[f], und[m])

    blinks = np.fromfile(rec / "blinks ps1.raw", BLINK_DT)
    in_blink = np.zeros(len(t), bool)
    for b in blinks:
        in_blink |= (t >= b["start"]) & (t <= b["end"])
    worn = np.fromfile(rec / "worn ps1.raw", "u1")      # one value per gaze sample
    worn_t = np.fromfile(rec / "gaze ps1.time", "<i8")[: len(worn)]
    wi = np.clip(np.searchsorted(worn_t, t), 0, len(worn) - 1)

    g = pd.DataFrame(dict(
        timestamp_ns=t, t_stim_s=((t - start_ns) / 1e9).round(4),
        scene_x_raw=xy[:, 0].round(2), scene_y_raw=xy[:, 1].round(2),
        scene_x=xy_c[:, 0].round(2), scene_y=xy_c[:, 1].round(2),
        stim_x=stim[:, 0].round(1), stim_y=stim[:, 1].round(1),
        n_tags=n_tags[fi], blink=in_blink, worn=worn[wi].astype(bool)))
    g["on_screen"] = g.stim_x.between(0, STIM_W) & g.stim_y.between(0, STIM_H)
    g["valid"] = (g.n_tags >= 3) & ~g.blink & g.worn

    fx = np.fromfile(rec / "fixations ps1.raw", FIX_DT)
    fx = fx[(fx["event_type"] == 1) & (fx["end"] > start_ns) & (fx["start"] < end_ns)]
    frows = []
    for k, f in enumerate(fx):
        m = (g.timestamp_ns >= f["start"]) & (g.timestamp_ns <= f["end"]) & (g.n_tags >= 3)
        frows.append(dict(fixation_id=k, start_ns=f["start"], end_ns=f["end"],
                          t_start_s=round((f["start"] - start_ns) / 1e9, 4),
                          t_end_s=round((f["end"] - start_ns) / 1e9, 4),
                          duration_ms=round((f["end"] - f["start"]) / 1e6, 1),
                          stim_x=round(g.stim_x[m].mean(), 1) if m.any() else np.nan,
                          stim_y=round(g.stim_y[m].mean(), 1) if m.any() else np.nan,
                          n_samples=int(m.sum())))
    fdf = pd.DataFrame(frows)
    fdf["on_screen"] = fdf.stim_x.between(0, STIM_W) & fdf.stim_y.between(0, STIM_H)
    bdf = pd.DataFrame(dict(start_ns=blinks["start"], end_ns=blinks["end"]))
    bdf = bdf[(bdf.end_ns > start_ns) & (bdf.start_ns < end_ns)].copy()
    bdf["t_start_s"] = ((bdf.start_ns - start_ns) / 1e9).round(4)
    bdf["duration_ms"] = ((bdf.end_ns - bdf.start_ns) / 1e6).round(1)

    od = OUT / label
    od.mkdir(parents=True, exist_ok=True)
    g.to_csv(od / "gaze.csv", index=False)
    fdf.to_csv(od / "fixations.csv", index=False)
    bdf.to_csv(od / "blinks.csv", index=False)
    qc_figure(rec, od / "qc.png", start_ns, Hf, ts_scene, Hs, K, D, g, label)
    v = g[g.valid]
    return (f"{label}: {len(g)} samples, valid {g.valid.mean():.1%}, on screen {v.on_screen.mean():.1%} of valid, "
            f"{len(fdf)} fixations, offset {tuple(float(round(v, 1)) for v in offset)}")


def qc_figure(rec, path, start_ns, Hf, ts_scene, Hs, K, D, g, label):
    """Six scene frames across the clip: fitted video area (green) and 1 s of gaze (red)."""
    cap = cv2.VideoCapture(str(rec / "Neon Scene Camera v1 ps1.mp4"))
    tiles = []
    for s in np.linspace(10, CLIP_S - 10, 6):
        f = int(np.searchsorted(ts_scene, start_ns + s * 1e9))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, fr = cap.read()
        if not ok:
            continue
        if not np.isnan(Hf[f, 0, 0]):
            inv = np.linalg.inv(Hs @ Hf[f])
            edge = np.concatenate([np.linspace(a, b, 40) for a, b in
                                   zip([[0, 0], [STIM_W, 0], [STIM_W, STIM_H], [0, STIM_H]],
                                       [[STIM_W, 0], [STIM_W, STIM_H], [0, STIM_H], [0, 0]])])
            poly = distort(apply_h(inv, edge), K, D)
            cv2.polylines(fr, [poly.astype(np.int32)], True, (0, 255, 0), 3)
        w = g[(g.t_stim_s > s - 0.5) & (g.t_stim_s < s + 0.5)]
        for x, y in zip(w.scene_x, w.scene_y):
            cv2.circle(fr, (int(x), int(y)), 6, (0, 0, 255), -1)
        cv2.putText(fr, f"{label}  t={s:.0f}s", (20, 60), 0, 1.8, (255, 255, 255), 4)
        tiles.append(cv2.resize(fr, (640, 480)))
    cap.release()
    while len(tiles) < 6:
        tiles.append(np.zeros((480, 640, 3), np.uint8))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))


def applied_offsets():
    if OFFSETS_FILE.exists():
        return {k: tuple(v) for k, v in json.loads(OFFSETS_FILE.read_text()).items()}
    return dict(OFFSETS)


def stage_map():
    df = pd.read_csv(OUT / "recordings.csv")
    quads = json.loads((OUT / "surfaces.json").read_text())
    offs = applied_offsets()
    jobs = [(r.recording, r.label, r.participant, int(r.start_ns), quads[r.recording],
             offs.get(r.label, offs.get(r.participant, (0.0, 0.0)))) for r in df.itertuples()]
    with ProcessPoolExecutor(5) as ex:
        for line in ex.map(map_one, jobs):
            print(line, flush=True)


# ---------------------------------------------------------------------- offsets

# Participants whose gaze is visibly off the screen in qc.png never serve as
# reference: shawn (reported, no offset correction) and lucas (gaze on the
# keyboard for long stretches; 43-58% of samples on screen against 80-97%).
REF_EXCLUDE = ("shawn", "lucas")


def stage_offsets(exclude=REF_EXCLUDE):
    """Constant scene-px offset per recording that best matches the others' gaze.

    Reference at each 1/30 s bin = median stimulus-px gaze of the OTHER
    participants who watched that video (participants in `exclude` never
    serve as reference). That point is carried back through this
    recording's own homography and lens model into raw scene pixels, and the
    offset is the median of (reference - own gaze). Spread is the IQR over
    10-second blocks.
    """
    df = pd.read_csv(OUT / "recordings.csv")
    quads = json.loads((OUT / "surfaces.json").read_text())
    gz = {r.label: pd.read_csv(OUT / r.label / "gaze.csv") for r in df.itertuples()}
    rows = []
    for r in df.itertuples():
        rec = RAW_BY_ID()[r.recording]
        K, D = calib(rec)
        d = np.load(CACHE / f"{r.recording}.scan.npz")
        ts_scene, Hf = d["ts"], d["H"]
        Hs = screen_h(quads[r.recording])
        others = [o.label for o in df.itertuples()
                  if o.stimulus == r.stimulus and o.participant != r.participant
                  and o.participant not in exclude]
        ref = pd.concat([gz[o][gz[o].valid & gz[o].on_screen].assign(who=o) for o in others])
        ref["bin"] = (ref.t_stim_s * 30).astype(int)
        # median within each participant first, then across participants
        med = ref.groupby(["bin", "who"])[["stim_x", "stim_y"]].median().groupby("bin").median()
        nref = ref.groupby("bin").who.nunique()
        med = med[nref >= 2]

        g = gz[r.label]
        g = g[g.valid].copy()
        g["bin"] = (g.t_stim_s * 30).astype(int)
        g = g[g.bin.isin(med.index)]
        fi = np.clip(np.searchsorted(ts_scene, g.timestamp_ns.values), 0, len(ts_scene) - 1)
        refxy = med.loc[g.bin, ["stim_x", "stim_y"]].values
        back = np.full((len(g), 2), np.nan)
        for f in np.unique(fi):
            m = fi == f
            if not np.isnan(Hf[f, 0, 0]):
                back[m] = apply_h(np.linalg.inv(Hs @ Hf[f]), refxy[m])
        back = distort(back, K, D) if len(back) else back
        own = g[["scene_x_raw", "scene_y_raw"]].values
        diff = back - own
        okm = ~np.isnan(diff).any(1)
        diff, tt = diff[okm], g.t_stim_s.values[okm]
        dx, dy = np.median(diff, 0)
        blocks = np.array([np.median(diff[(tt >= a) & (tt < a + 10)], 0)
                           for a in range(0, int(CLIP_S), 10) if ((tt >= a) & (tt < a + 10)).sum() > 200])
        q = np.percentile(blocks, [25, 75], 0)
        # agreement in stimulus px, before and after shifting by this offset
        gs = gz[r.label]
        gs = gs[gs.valid].copy()
        gs["bin"] = (gs.t_stim_s * 30).astype(int)
        gs = gs[gs.bin.isin(med.index)]
        dist0 = np.hypot(*(gs[["stim_x", "stim_y"]].values - med.loc[gs.bin].values).T)
        rows.append(dict(label=r.label, participant=r.participant, stimulus=r.stimulus,
                         reference=" ".join(o.split("_")[1] for o in others),
                         dx_scene_px=round(dx, 1), dy_scene_px=round(dy, 1),
                         dx_iqr=f"{q[0, 0]:.0f}..{q[1, 0]:.0f}", dy_iqr=f"{q[0, 1]:.0f}..{q[1, 1]:.0f}",
                         n_blocks=len(blocks), samples=int(okm.sum()),
                         median_dist_to_group_stim_px=round(float(np.median(dist0)), 1)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "offsets.csv", index=False)
    print(out.to_string(index=False))
    return out


def stage_tagcal(max_dev=60.0):
    """Offset = tag centre - fixation, per tag, for the windows in TAG_CAL.

    A fixation is assigned to the tag nearest its mean gaze, on the scene
    frame at its midpoint. When the tag being looked at is not detected on
    that frame the nearest one is the wrong one, so fixations whose offset
    lies more than `max_dev` px from the median of all of them are dropped.
    """
    det = _detector()
    rows, offs = [], {}
    for who, (rid, a, b) in TAG_CAL.items():
        rec = RAW_BY_ID()[rid]
        ts = scene_times(rec)
        fx = np.fromfile(rec / "fixations ps1.raw", FIX_DT)
        fx = fx[(fx["event_type"] == 1) & ((fx["start"] - ts[0]) / 1e9 >= a) & ((fx["end"] - ts[0]) / 1e9 <= b)]
        cap = cv2.VideoCapture(str(rec / "Neon Scene Camera v1 ps1.mp4"))
        frame_for_fig = None
        for f in fx:
            fi = int(np.searchsorted(ts, (f["start"] + f["end"]) // 2))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            c, ids, _ = det.detectMarkers(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
            if ids is None:
                continue
            cent = {int(m): cc.reshape(4, 2).mean(0) for cc, m in zip(c, ids.ravel()) if int(m) in CAN}
            if len(cent) == 4 and frame_for_fig is None:
                frame_for_fig = (fr.copy(), cent)
            g = np.array([f["mx"], f["my"]], float)
            tag = min(cent, key=lambda k: np.linalg.norm(cent[k] - g))
            rows.append(dict(participant=who, recording=rid, t_start_s=round((f["start"] - ts[0]) / 1e9, 3),
                             duration_ms=round((f["end"] - f["start"]) / 1e6), tag=tag,
                             gaze_x=round(g[0], 1), gaze_y=round(g[1], 1),
                             tag_x=round(cent[tag][0], 1), tag_y=round(cent[tag][1], 1),
                             dx=round(cent[tag][0] - g[0], 1), dy=round(cent[tag][1] - g[1], 1)))
        cap.release()
        df = pd.DataFrame([r for r in rows if r["participant"] == who])
        med = df[["dx", "dy"]].median().values
        df["used"] = np.hypot(df.dx - med[0], df.dy - med[1]) <= max_dev
        per_tag = df[df.used].groupby("tag")[["dx", "dy"]].median()
        off = per_tag.mean().values
        offs[who] = [round(float(off[0]), 1), round(float(off[1]), 1)]
        print(f"{who}: {int(df.used.sum())}/{len(df)} fixations used, tags {per_tag.index.tolist()}")
        print(per_tag.round(1).to_string())
        print(f"offset {offs[who]}  (spread across tags {per_tag.std().round(1).tolist()})")
        rows = [r for r in rows if r["participant"] != who] + df.to_dict("records")
        if frame_for_fig is not None:
            # The head moves between fixations, so each fixation is drawn
            # relative to its own tag, placed at that tag in one frame.
            fr, cent = frame_for_fig
            for r in df.itertuples():
                c = cent[r.tag]
                raw = (int(c[0] - r.dx), int(c[1] - r.dy))
                col = (0, 0, 255) if r.used else (128, 128, 128)
                cv2.circle(fr, raw, 9, col, 2)
                if r.used:
                    cor = (int(raw[0] + off[0]), int(raw[1] + off[1]))
                    cv2.circle(fr, cor, 9, (0, 255, 0), -1)
            for k, c in cent.items():
                cv2.drawMarker(fr, (int(c[0]), int(c[1])), (255, 255, 0), cv2.MARKER_CROSS, 40, 3)
            cv2.putText(fr, f"{who}: red = raw fixations, green = corrected by {offs[who]}", (20, 50), 0, 1.2,
                        (255, 255, 255), 3)
            cv2.imwrite(str(OUT / "tag_calibration.png"), fr)
    pd.DataFrame(rows).to_csv(OUT / "tag_calibration.csv", index=False)
    _merge_offsets(offs)


def _merge_offsets(new):
    cur = json.loads(OFFSETS_FILE.read_text()) if OFFSETS_FILE.exists() else {}
    cur.update(new)
    OFFSETS_FILE.write_text(json.dumps(cur, indent=1))


def _remapper(label, df, quads):
    """Valid gaze of one recording -> stimulus px for any trial offset."""
    r = df[df.label == label].iloc[0]
    rec = RAW_BY_ID()[r.recording]
    K, D = calib(rec)
    d = np.load(CACHE / f"{r.recording}.scan.npz")
    Hf, ts = d["H"], d["ts"]
    Hs = screen_h(quads[r.recording])
    g = pd.read_csv(OUT / label / "gaze.csv")
    g = g[g.valid]
    raw = g[["scene_x_raw", "scene_y_raw"]].values
    fi = np.clip(np.searchsorted(ts, g.timestamp_ns.values), 0, len(ts) - 1)
    frames = [(f, fi == f) for f in np.unique(fi)]

    def remap(off):
        und = undistort(raw + np.asarray(off, float), K, D)
        out = np.full((len(g), 2), np.nan)
        for f, m in frames:
            out[m] = apply_h(Hs @ Hf[f], und[m])
        return out[~np.isnan(out).any(1)]
    return remap


def stage_screenfit(dys=np.arange(-250, 251, 5)):
    df = pd.read_csv(OUT / "recordings.csv")
    quads = json.loads((OUT / "surfaces.json").read_text())
    rows, offs = [], {}
    for who, stims in SCREEN_FIT.items():
        labels = df[(df.participant == who) & (df.stimulus.isin(stims) if stims else True)].label
        best = {}
        for label in labels:
            remap = _remapper(label, df, quads)
            for dy in dys:
                xy = remap((0.0, dy))
                on = np.mean((xy[:, 0] >= 0) & (xy[:, 0] <= STIM_W) & (xy[:, 1] >= 0) & (xy[:, 1] <= STIM_H))
                rows.append(dict(participant=who, label=label, dy_scene_px=int(dy), on_screen=round(float(on), 4)))
            sub = pd.DataFrame([r for r in rows if r["label"] == label])
            b = sub.loc[sub.on_screen.idxmax()]
            near = sub[sub.on_screen >= b.on_screen - 0.02].dy_scene_px
            best[label] = float(b.dy_scene_px)
            print(f"{label}: best dy {b.dy_scene_px} (within 2 pts: {near.min()}..{near.max()}), "
                  f"on screen {sub[sub.dy_scene_px == 0].on_screen.iloc[0]:.1%} -> {b.on_screen:.1%}")
        if stims is None:
            offs[who] = [0.0, round(float(np.mean(list(best.values()))), 1)]
            print(f"{who}: offset {offs[who]}")
        else:
            for label, dy in best.items():
                offs[label] = [0.0, round(dy, 1)]
                print(f"{label}: offset {offs[label]}")
    pd.DataFrame(rows).to_csv(OUT / "screen_fit.csv", index=False)
    _merge_offsets(offs)


STAGES = {"scan": stage_scan, "match": stage_match, "surface": stage_surface,
          "tagcal": stage_tagcal, "screenfit": stage_screenfit,
          "map": stage_map, "offsets": stage_offsets}

if __name__ == "__main__":
    args = sys.argv[1:] or ["all"]
    if args == ["all"]:
        args = list(STAGES)
    for a in args:
        print(f"== {a}", flush=True)
        STAGES[a]()

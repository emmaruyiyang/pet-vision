#!/usr/bin/env python3
"""Render docs/live-aoi-vertical/ to a finished video, offline.

The page splits the 1600x450 source frame down the middle and stacks the two
halves -- human 1.6 m above, dog 0.45 m below -- then draws the live AOI
readout underneath. This does the same thing with ffmpeg and Pillow instead of
a canvas, so the result is a clean encode rather than a screen capture: no
dropped frames, no cursor, no browser chrome, and the whole five minutes comes
out in about a minute at 5x.

The layout constants below mirror docs/live-aoi-vertical/index.html. If you
change one, change the other -- there is no shared source for them.

    python3 scripts/render_ig_clip.py                      # 4:5, 5x
    python3 scripts/render_ig_clip.py --format 9:16 --speed 4
"""

import argparse, json, subprocess, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dog_vision import LMS2RGB, PROJECT, RGB2LMS, dichromat   # the confirmed filter


def dichromat_lut(kind):
    """A fast stand-in for dog_vision.dichromat, same matrix, same linear space.

    dichromat() runs the sRGB transfer function over every pixel in float64,
    which costs more per frame than the rest of this script put together. The
    maths here is identical; only the two transfer functions are tabulated --
    256 entries in, 4096 buckets out -- and the matrix multiply drops to
    float32. verify_lut() checks the two agree before any frame is rendered.
    """
    m = (LMS2RGB @ PROJECT[kind] @ RGB2LMS).T.astype(np.float32)

    x = np.arange(256, dtype=np.float32) / 255.0
    to_linear = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)

    n = 4096
    y = np.arange(n, dtype=np.float32) / (n - 1)
    to_srgb = np.where(y <= 0.0031308, y * 12.92, 1.055 * y ** (1 / 2.4) - 0.055)
    to_srgb = np.clip(to_srgb * 255.0 + 0.5, 0, 255).astype(np.uint8)

    def apply(rgb_u8):
        lin = to_linear[rgb_u8]
        out = lin.reshape(-1, 3) @ m
        idx = np.clip(out * (n - 1), 0, n - 1).astype(np.int32)
        return to_srgb[idx].reshape(rgb_u8.shape)

    return apply


def verify_lut(kind, tol=2):
    """Refuse to render if the fast path has drifted from the reference."""
    rng = np.random.default_rng(0)
    probe = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    ref  = dichromat(probe, kind).astype(np.int16)
    fast = dichromat_lut(kind)(probe).astype(np.int16)
    worst = int(np.abs(ref - fast).max())
    if worst > tol:
        sys.exit(f"dichromat fast path differs from dog_vision by {worst} levels")
    return worst

ROOT  = Path(__file__).resolve().parent.parent
VIDEO = ROOT / "docs" / "media" / "walk-05-10.mp4"
DATA  = ROOT / "docs" / "live-aoi" / "data.json"

SRC_W, SRC_H = 800, 450          # one half of the source frame

# ---- palette, lifted from the page ----------------------------------------
BG     = (9, 9, 11)
TEXT   = (232, 232, 234)
DIM    = (117, 117, 126)
FAINT  = (74, 74, 83)
HUMAN  = (107, 168, 232)
DOG    = (226, 136, 75)
AOI_COLORS = {
    "ground": (176, 141, 94), "vegetation": (90, 168, 108),
    "furniture": (199, 111, 160), "human": (107, 168, 232),
    "vehicle": (224, 178, 74), "structure": (127, 143, 171),
    "sky": (143, 196, 232), "signage": (224, 90, 74),
    "door": (168, 132, 204), "other": (110, 110, 120),
}
EN = {
    "ground": "Ground / paving", "vegetation": "Vegetation", "furniture": "Furniture",
    "human": "People", "vehicle": "Vehicles", "structure": "Built structure",
    "sky": "Sky", "signage": "Signage", "door": "Doors", "other": "Other",
}

#  head is 0: picture and readout, nothing else. See the note in the page.
FORMATS = {
    "4:5":  dict(W=1080, H=1350, head=0, foot=212, rows=4),
    "1:1":  dict(W=1080, H=1080, head=0, foot=172, rows=3),
    "9:16": dict(W=1080, H=1920, head=0, foot=430, rows=7),
}

FONT_FILE = "/System/Library/Fonts/HelveticaNeue.ttc"


FACE = {"regular": 0, "bold": 1, "medium": 10}   # indices inside the .ttc


def font(size, index=0):
    try:
        return ImageFont.truetype(FONT_FILE, size, index=index)
    except Exception:
        return ImageFont.load_default(size)


def _greedy(draw, words, fnt, max_w):
    lines, line = [], ""
    for word in words:
        trial = f"{line} {word}".strip()
        if line and draw.textlength(trial, font=fnt) > max_w:
            lines.append(line)
            line = word
        else:
            line = trial
    if line:
        lines.append(line)
    return lines


def wrap(draw, text, fnt, max_w):
    """Greedy wrap, then rebalance so the last line is not a stub.

    Greedy alone gives '...360 camera to / the dog.', which hangs a preposition
    at the break. Re-running it against the average line width instead of the
    full column evens the lines out, and we keep it only if the line count did
    not change.
    """
    words = text.split()
    lines = _greedy(draw, words, fnt, max_w)
    if len(lines) < 2:
        return lines
    target = draw.textlength(text, font=fnt) / len(lines)
    even = _greedy(draw, words, fnt, target * 1.06)
    if len(even) == len(lines) and max(draw.textlength(l, font=fnt) for l in even) <= max_w:
        return even
    return lines


def intro_overlay(W, H, y_centre, text, max_px=72):
    """The opening headline, drawn once and then faded by alpha per frame.

    It sits over the top panel rather than on a card of its own: a black title
    card at the head of a reel is dead air, and the first second is the only
    one most viewers give it. The scrim is a vertical gradient, not a box, so
    the picture still reads behind the words.
    """
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    size, margin = max_px, 64
    while size > 28:
        f = font(size, FACE["bold"])
        lines = wrap(d, text, f, W - 2*margin)
        if len(lines) <= 3:
            break
        size -= 4
    line_h = size * 1.18
    block_h = line_h * len(lines)
    top = y_centre - block_h/2

    # gradient scrim, strongest behind the words
    pad = int(line_h * 1.1)
    for i in range(int(block_h + pad*2)):
        y = top - pad + i
        if not (0 <= y < H):
            continue
        k = i / max(1, block_h + pad*2 - 1)
        alpha = int(195 * (1 - abs(k - 0.5) * 2) ** 0.6)
        d.rectangle([0, y, W, y], fill=(0, 0, 0, alpha))

    for j, ln in enumerate(lines):
        d.text((W/2, top + line_h*j + line_h/2), ln, font=font(size, FACE["bold"]),
               fill=(255, 255, 255, 255), anchor="mm")
    return layer


# ---- sampling: the page's two functions, verbatim in behaviour -------------
def sample_at(t, ts, vs):
    if not ts:
        return None
    if t <= ts[0]:
        return vs[0]
    if t >= ts[-1]:
        return vs[-1]
    lo, hi = 0, len(ts) - 1
    while hi - lo > 1:
        m = (lo + hi) // 2
        if ts[m] <= t:
            lo = m
        else:
            hi = m
    f = (t - ts[lo]) / (ts[hi] - ts[lo])
    a, b = vs[lo], vs[hi]
    if a is None or b is None:
        return b if a is None else a
    return a + (b - a) * f


def smooth_at(t, ts, vs, win=3.0):
    if win <= 0:
        return sample_at(t, ts, vs)
    s, n, u = 0.0, 0, t - win / 2
    while u <= t + win / 2 + 1e-9:
        v = sample_at(min(max(u, ts[0]), ts[-1]), ts, vs)
        if v is not None:
            s += v
            n += 1
        u += 0.5
    return s / n if n else None


def mmss(s):
    return f"{int(s // 60):02d}:{int(s % 60):02d}"


def tracked(draw, xy, text, fnt, fill, spacing):
    """Letter-spaced text; Pillow has no tracking of its own."""
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=fnt, fill=fill)
        x += draw.textlength(ch, font=fnt) + spacing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", default="4:5", choices=list(FORMATS))
    ap.add_argument("--speed", type=float, default=5.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seconds", type=float, default=None,
                    help="render only the first N seconds of walk time (for a quick look)")
    ap.add_argument("--dichromat", choices=["none"] + sorted(PROJECT), default="none",
                    help="run the panels through the dog-vision filter "
                         "(deuteranopia is the one the study uses)")
    ap.add_argument("--blur-frames", type=int, default=1, metavar="N",
                    help="average N source frames into each output frame. At the "
                         "default speed 5 of them are otherwise thrown away, so "
                         "--blur-frames 5 is a true full-shutter blur rather than "
                         "a post effect; 1 turns it off")
    ap.add_argument("--intro", default=None, metavar="TEXT",
                    help="headline held over the opening seconds, then faded out")
    ap.add_argument("--intro-seconds", type=float, default=2.5,
                    help="how long the headline stays up (default 2.5)")
    ap.add_argument("--filter-panel", choices=["dog", "both"], default="dog",
                    help="which panel the dichromat and the blur apply to. 'dog' "
                         "leaves the human panel as shot, so the pair reads as "
                         "'how we see it / how the dog does'; 'both' treats the "
                         "stack as one picture")
    a = ap.parse_args()

    if not VIDEO.exists() or not DATA.exists():
        sys.exit(f"missing input: {VIDEO if not VIDEO.exists() else DATA}")

    F = FORMATS[a.format]
    W, H, head, foot = F["W"], F["H"], F["head"], F["foot"]

    # same fit as the page: panels keep the source aspect, never cropped
    avail = H - head - foot
    panel_h = min(avail / 2, W * SRC_H / SRC_W)
    panel_w = panel_h * SRC_W / SRC_H
    px = round((W - panel_w) / 2)
    py = round(head + (avail - panel_h * 2) / 2)
    pw, ph = round(panel_w), round(panel_h)
    y_human, y_dog = py, py + ph

    D = json.loads(DATA.read_text())
    T0, DUR = D["start_s"], D["duration_s"]
    if a.seconds:
        DUR = min(DUR, a.seconds)

    comp = D["composition"]
    score = {}
    for g in D["groups"]:
        if g == "animal":
            continue
        h = comp["human"]["series"].get(g) or []
        d = comp["dog"]["series"].get(g) or []
        if max(h + d, default=0) > 0.03:
            score[g] = (sum(x or 0 for x in h) / max(len(h), 1)
                        + sum(x or 0 for x in d) / max(len(d), 1)) / 2
    groups = sorted(score, key=score.get, reverse=True)[:F["rows"]]

    n_frames = int(DUR / a.speed * a.fps)

    see = dichromat_lut(a.dichromat) if a.dichromat != "none" else None
    if see:
        drift = verify_lut(a.dichromat)

    tag = "".join(["", f"-{a.dichromat[:5]}" if see else "",
                   f"-blur{a.blur_frames}" if a.blur_frames > 1 else "",
                   "-dogonly" if a.filter_panel == "dog"
                                 and (see or a.blur_frames > 1) else ""])
    out = Path(a.out) if a.out else (
        ROOT / "deliverable"
        / f"pet-vision-stacked-{a.format.replace(':','x')}-{a.speed:g}x{tag}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"{a.format} {W}x{H} · panels {pw}x{ph} · {len(groups)} rows · "
          f"{a.speed:g}x · {n_frames} frames ≈ {n_frames/a.fps:.1f}s", flush=True)
    where = "dog panel only" if a.filter_panel == "dog" else "both panels"
    if see:
        print(f"dichromat: {a.dichromat}, {where}, "
              f"max {drift} level(s) from dog_vision", flush=True)
    if a.blur_frames > 1:
        print(f"motion blur: {a.blur_frames} source frames averaged per output frame "
              f"({a.blur_frames/a.speed*100:.0f}% shutter), {where}", flush=True)

    #  Smooth once onto the data's own 1 Hz grid and interpolate that, rather
    #  than running the moving average per frame: at 5x, six output frames sit
    #  inside one walk second and were each re-averaging the same window. Same
    #  numbers, and it is what the page already does for its timeline.
    SM = {}
    for g in groups:
        for view in ("human", "dog"):
            ts = comp[view]["t"]
            SM[view, g] = (ts, [smooth_at(t, ts, comp[view]["series"][g]) for t in ts])

    # type sizes follow the row band, exactly as the page does
    row_h = (foot - 56) / max(1, len(groups))
    fs = int(max(16, min(27, row_h * 0.5)))
    f_label, f_small, f_pill = font(fs), font(12), font(17)

    # ---- fonts and bars are static; prebuild the chrome once --------------
    chrome = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    cd = ImageDraw.Draw(chrome)
    fy = H - foot
    cd.rectangle([36, fy, W - 36, fy], fill=(255, 255, 255, 18))
    tracked(cd, (36, fy + 16), "SHARE OF FRAME", f_small, FAINT, 2.0)
    for text, col, right in (("HUMAN", HUMAN, W - 124), ("/", FAINT, W - 108), ("DOG", DOG, W - 36)):
        w = cd.textlength(text, font=f_small) + 2.0 * (len(text) - 1)
        tracked(cd, (right - w, fy + 16), text, f_small, col, 2.0)

    top = fy + 44
    for i, g in enumerate(groups):
        y = top + i * row_h
        cy = y + row_h / 2 - 6
        cd.rectangle([36, y + row_h / 2 - 9, 42, y + row_h / 2 - 3],
                     fill=AOI_COLORS.get(g, (119, 119, 119)))
        cd.text((54, cy), EN.get(g, g), font=f_label, fill=TEXT, anchor="lm")

    # ---- decode, composite, encode ---------------------------------------
    #  tmix sits BEFORE setpts, so it averages neighbours at the source rate --
    #  the frames the speed-up is about to discard -- and -r then keeps every
    #  fifth of those averages. Blurring after the drop would only smear the
    #  survivors into each other, which is not the same picture.
    #
    #  For --filter-panel dog the frame has to come apart here rather than in
    #  Python: tmix works on whole frames, so the only way to blur one half is
    #  to crop the two apart, blur one branch, and stack them back into the
    #  1600x450 layout the loop below expects.
    speed = f"setpts=PTS/{a.speed}"
    mix = f"tmix=frames={a.blur_frames},"
    if a.blur_frames > 1 and a.filter_panel == "dog":
        stage = ["-filter_complex",
                 f"[0:v]crop={SRC_W}:{SRC_H}:0:0,{speed}[h];"
                 f"[0:v]crop={SRC_W}:{SRC_H}:{SRC_W}:0,{mix}{speed}[d];"
                 f"[h][d]hstack=inputs=2[v]",
                 "-map", "[v]"]
    else:
        stage = ["-vf", (mix if a.blur_frames > 1 else "") + speed]

    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(VIDEO), *stage, "-r", str(a.fps),
         "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE)
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(a.fps), "-i", "-",
         "-c:v", "libx264", "-preset", "medium", "-crf", "18",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE)

    #  Centred on the lower third of the top panel: clear of the HUMAN pill,
    #  and clear of the seam, so neither view is masked at the moment the
    #  viewer is deciding whether the two differ.
    intro = intro_overlay(W, H, y_human + ph*0.68, a.intro) if a.intro else None
    intro_n = int(a.intro_seconds * a.fps)
    fade_n = max(1, int(0.5 * a.fps))

    frame_bytes = SRC_W * 2 * SRC_H * 3
    bar_x, bar_w = 310, W - 310 - 170
    bar_h = min(8, row_h * 0.15)
    gap = bar_h + 4

    try:
        for i in range(n_frames):
            raw = dec.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                print(f"source ended at frame {i}", flush=True)
                break
            #  Filter the source frame, not the panels: it is the smaller of the
            #  two (720k px against 1.15M once scaled up) and it keeps the two
            #  halves on one array. The dog half is the right one, as it was in
            #  the hstack that built this file.
            if see:
                arr = np.frombuffer(raw, np.uint8).reshape(SRC_H, SRC_W * 2, 3).copy()
                if a.filter_panel == "dog":
                    arr[:, SRC_W:] = see(arr[:, SRC_W:])
                else:
                    arr = see(arr)
                src = Image.fromarray(arr)
            else:
                src = Image.frombytes("RGB", (SRC_W * 2, SRC_H), raw)
            t = T0 + i / a.fps * a.speed

            #  BICUBIC, not LANCZOS: this is a 1.2x upscale, where the two are
            #  indistinguishable, and LANCZOS cost more than the encode did.
            fr = Image.new("RGB", (W, H), BG)
            fr.paste(src.resize((pw, ph), Image.BICUBIC, (0, 0, SRC_W, SRC_H)), (px, y_human))
            fr.paste(src.resize((pw, ph), Image.BICUBIC, (SRC_W, 0, SRC_W * 2, SRC_H)), (px, y_dog))

            d = ImageDraw.Draw(fr, "RGBA")
            d.rectangle([px, y_dog - 1, px + pw, y_dog], fill=(255, 255, 255, 56))

            for y0, label, col in ((y_human, "HUMAN · 1.6 M", HUMAN), (y_dog, "DOG · 0.45 M", DOG)):
                tw = d.textlength(label, font=f_pill) + 44
                d.rounded_rectangle([px + 16, y0 + 16, px + 16 + tw, y0 + 50], 3,
                                    fill=(0, 0, 0, 117), outline=(255, 255, 255, 36))
                d.ellipse([px + 28, y0 + 29, px + 36, y0 + 37], fill=col)
                d.text((px + 44, y0 + 33), label, font=f_pill, fill=(228, 228, 232), anchor="lm")

            fr.paste(chrome, (0, 0), chrome)

            for j, g in enumerate(groups):
                y = top + j * row_h
                cy = y + row_h / 2 - 6
                hv = sample_at(t, *SM["human", g]) or 0
                dv = sample_at(t, *SM["dog", g])   or 0
                by = y + row_h / 2 - gap / 2 - bar_h / 2 - 2
                for v, col, off in ((hv, HUMAN, 0), (dv, DOG, gap)):
                    d.rectangle([bar_x, by + off, bar_x + bar_w, by + off + bar_h],
                                fill=(255, 255, 255, 18))
                    d.rectangle([bar_x, by + off, bar_x + bar_w * min(1, v), by + off + bar_h],
                                fill=col)
                d.text((W - 124, cy), f"{round(hv*100)}%", font=f_label, fill=HUMAN, anchor="rm")
                d.text((W - 108, cy), "/",                 font=f_label, fill=FAINT, anchor="rm")
                d.text((W - 36,  cy), f"{round(dv*100)}%", font=f_label, fill=DOG,   anchor="rm")

            if intro is not None and i < intro_n:
                k = min(1.0, (intro_n - i) / fade_n)
                if k >= 0.999:
                    fr.paste(intro, (0, 0), intro)
                else:
                    faded = intro.copy()
                    faded.putalpha(intro.getchannel("A").point(lambda v: int(v * k)))
                    fr.paste(faded, (0, 0), faded)

            enc.stdin.write(fr.tobytes())
            if i % 150 == 0:
                print(f"  {i}/{n_frames}", flush=True)
    finally:
        # kill the decoder before closing the pipe: with --seconds it is still
        # mid-file, and closing first makes it shout about a broken pipe
        dec.terminate()
        dec.stdout.close()
        dec.wait()
        enc.stdin.close()
        enc.wait()

    print(f"wrote {out}  ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()

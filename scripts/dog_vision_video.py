#!/usr/bin/env python3
"""Apply the dog-colour (dichromat) filter from dog_vision.py to a whole video.

Per-frame numpy would be slow on minutes of 1080p50, so this bakes the exact same
transform -- sRGB -> linear -> Brettel/Vienot dichromat -> sRGB, see
dog_vision.py for the caveats -- into a 3D LUT (.cube) and lets ffmpeg's lut3d
filter apply it with tetrahedral interpolation. A 65-point LUT stays within about
one 8-bit code value of the direct per-pixel result.

Colour only. No acuity blur, so colour stays the one variable under test.

Usage
-----
    python3 dog_vision_video.py in.mp4 out.mp4
    python3 dog_vision_video.py in.mp4 out.mp4 --type protanopia
    python3 dog_vision_video.py in.mp4 test.png --frame 60      # one frame, side by side
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dog_vision import LMS2RGB, PROJECT, RGB2LMS, dichromat, srgb_to_linear  # noqa: E402


def write_cube(path, kind, size=65):
    """A .cube LUT whose entries are dichromat() of each grid colour."""
    g = np.linspace(0.0, 1.0, size)
    # .cube order: red varies fastest, then green, then blue
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")
    grid = np.stack([r, gg, b], axis=-1).reshape(-1, 3)
    # dichromat() takes 0-255 sRGB; feed floats so the grid is not quantised
    lin = srgb_to_linear(grid * 255.0)
    out = np.clip(lin @ (LMS2RGB @ PROJECT[kind] @ RGB2LMS).T, 0.0, 1.0)
    out = np.where(out <= 0.0031308, out * 12.92,
                   1.055 * out ** (1 / 2.4) - 0.055)
    with open(path, "w") as f:
        f.write(f"TITLE \"dog {kind}\"\nLUT_3D_SIZE {size}\n")
        f.write("DOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n")
        for row in out:
            f.write(f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--type", default="deuteranopia",
                    choices=["deuteranopia", "protanopia"])
    ap.add_argument("--frame", type=float,
                    help="render one frame at this second, original | filtered")
    ap.add_argument("--bitrate", default="30M")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        cube = Path(tmp) / "dog.cube"
        write_cube(cube, args.type)
        lut = f"lut3d=file='{cube}':interp=tetrahedral"

        if args.frame is not None:
            vf = (f"format=rgb24,split[a][b];[b]{lut}[f];[a][f]hstack")
            cmd = ["ffmpeg", "-v", "error", "-y", "-ss", str(args.frame),
                   "-i", args.src, "-frames:v", "1", "-filter_complex", vf,
                   args.dst]
        else:
            cmd = ["ffmpeg", "-hide_banner", "-stats", "-y", "-i", args.src,
                   "-map", "0:v:0", "-map", "0:a?",
                   "-vf", f"format=rgb24,{lut},format=yuv420p",
                   "-c:v", "hevc_videotoolbox", "-b:v", args.bitrate,
                   "-tag:v", "hvc1",
                   "-color_primaries", "bt709", "-color_trc", "bt709",
                   "-colorspace", "bt709", "-color_range", "tv",
                   "-c:a", "copy", "-movflags", "+faststart", args.dst]
        subprocess.run(cmd, check=True)

        if args.frame is None:
            return
        # check the LUT against the direct per-pixel transform on this frame
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", args.dst, "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        h = int(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "stream=height",
             "-of", "csv=p=0", args.dst], capture_output=True, text=True,
            check=True).stdout)
        img = np.frombuffer(raw, np.uint8).reshape(h, -1, 3)
        w = img.shape[1] // 2
        direct = dichromat(img[:, :w], args.type).astype(int)
        diff = np.abs(direct - img[:, w:].astype(int))
        print(f"LUT vs direct: mean {diff.mean():.2f}, max {diff.max()} (8-bit codes)")


if __name__ == "__main__":
    main()

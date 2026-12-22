#!/usr/bin/env python3
"""Semantic segmentation of the two 4-minute stimulus videos the Neon participants watched.

This is what lets gaze be read as "what was looked AT" (gaze on object classes)
rather than "where on the screen". The two videos share one timeline but not
one picture -- the cameras sit at 1.6 m and 0.45 m -- so the two views can only
be compared through the classes, never pixel by pixel.

Same model and the same class grouping as the rest of the project
(aoi_frames.py, gaze_aoi.py): SegFormer-B4 trained on ADE20K. The RAW ADE20K
class id is stored, not the AOI group, so a finer grouping (person, dog,
stairs, signboard...) can be made later without re-running the model.

Frames are sampled every 1/RATE s (t = 0, 0.2, 0.4 ... at 5 Hz), squashed to the
model's 512x512 input, and the logits are resized to 256x144 -- the video's own
16:9 -- before the argmax. A label cell is 7.5 x 7.5 stimulus px, well under the
gaze error (~1.5-2 deg, ~100 px).

Writes, per video, analysis/aoi/stimulus_seg/<view>_labels.npz:
    labels  uint8 (n, 144, 256)  ADE20K class id per cell
    t       float32 (n,)         seconds into the video
    names   ADE20K id -> label

Usage
-----
    .venv/bin/python scripts/segment_stimulus_video.py --limit 20     # speed check
    .venv/bin/python scripts/segment_stimulus_video.py                # both videos, 5 Hz
"""

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "aoi" / "stimulus_seg"
SRC = ROOT / "data" / "stimulus_video"   # copied from the KINGSTON drive; git-ignored
VIDEOS = {"human": SRC / "human-vision-169.mp4", "pet": SRC / "pet-vision-169.mp4"}
MODEL = "nvidia/segformer-b4-finetuned-ade-512-512"
IN = 512
OW, OH = 256, 144
DURATION = 240.0


def frames(path, rate, limit):
    """Yield (t, 512x512x3 uint8) sampled at `rate` Hz, decoded by ffmpeg."""
    n = int(DURATION * rate) if not limit else limit
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-t", f"{n / rate:.3f}",
           "-vf", f"fps={rate}:round=down,scale={IN}:{IN}:flags=area",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = IN * IN * 3
    k = 0
    while k < n:
        buf = p.stdout.read(size)
        if len(buf) < size:
            break
        yield k / rate, np.frombuffer(buf, np.uint8).reshape(IN, IN, 3)
        k += 1
    p.stdout.close()
    p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=5.0, help="frames per second sampled")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="frames per video (speed check)")
    ap.add_argument("--views", nargs="+", default=list(VIDEOS))
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSemanticSegmentation

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForSemanticSegmentation.from_pretrained(MODEL).to(dev).eval()
    names = {int(k): v for k, v in model.config.id2label.items()}
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{MODEL} on {dev}, {args.rate} Hz")

    def run(batch):
        x = torch.from_numpy(np.stack(batch)).to(dev).permute(0, 3, 1, 2).float() / 255
        with torch.no_grad():
            logits = model(pixel_values=(x - mean) / std).logits
            logits = F.interpolate(logits, size=(OH, OW), mode="bilinear", align_corners=False)
            return logits.argmax(1).to(torch.uint8).cpu().numpy()

    for view in args.views:
        t0 = time.time()
        ts, labels, batch = [], [], []
        for t, img in frames(VIDEOS[view], args.rate, args.limit):
            ts.append(t)
            batch.append(img)
            if len(batch) == args.batch:
                labels.append(run(batch))
                batch = []
                if len(ts) % 200 == 0:
                    el = time.time() - t0
                    print(f"  {view}: {len(ts)} frames, {el:.0f} s, {el / len(ts):.3f} s/frame", flush=True)
        if batch:
            labels.append(run(batch))
        labels = np.concatenate(labels)
        el = time.time() - t0
        out = OUT / (f"{view}_labels.npz" if not args.limit else f"{view}_labels_test.npz")
        np.savez_compressed(out, labels=labels, t=np.array(ts, np.float32),
                            names=np.array([names[i] for i in range(len(names))]))
        print(f"{view}: {len(ts)} frames in {el:.0f} s ({el / len(ts):.3f} s/frame) -> {out}")


if __name__ == "__main__":
    main()

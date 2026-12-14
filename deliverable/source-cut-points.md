# Where the combined video comes from

Recovered 2026-12-07, after the four Insta360 Studio exports that fed the
CapCut (剪映) project were deleted. Two independent methods agree.

## The chain

```
raw .insv  ──Insta360 Studio──>  dog-180.mp4 / human-180-{1,2,3}.mp4
                                        │
                                   剪映 "pet-vision"  (+ black.png filler)
                                        │
                              export/pet-vision-combined.mp4
                              1920x2160, 30 fps, 62779 frames, 2092.70 s
```

`pet-vision-dog.mp4` and `pet-vision-human.mp4` are later ffmpeg crops of the
top and bottom halves of the combined file — same 62779 frames, dog's audio on
both.

## Dog side — exact

Insta360 Studio treats `..._013.insv` and `..._014.insv` as ONE continuous
footage, 013 first. At 29.97002997 fps:

| | frames | seconds |
| --- | ---: | ---: |
| 013 | 0 – 53939 (53940) | 0 – 1799.798 |
| 014 | 53940 – 69752 (15813) | 1799.798 – 2327.425 |
| **concatenated total** | **69753** | **2327.425** |

The saved roughcut (`~/Documents/Insta360/Studio/FootageProject/831d5fc2…/footage_project.insprj`,
`projects[0]`, modified 2026-10-27 00:32) is `leftTrim = 0`, `rightTrim = 7053`:

- **keep frames 0 – 62699** = 62700 frames = **2092.092 s = 34:52.09**
- i.e. **013 in full** (00:00:00.00 → 29:59.80)
- plus **014 from 00:00:00.00 → 04:52.29** (8760 frames, 292.292 s)
- the last **7053 frames (235.34 s) of 014 are discarded** — 014 from 04:52.29
  to its end at 08:47.63

Audio cross-correlation against `pet-vision-combined.mp4` puts the 013→014
boundary at 292.36 s into 014 — two frames from the project file's 292.292 s.
The lag is constant to ±0.1 ms over 25 minutes, so there is no drift and no
speed change anywhere in the chain. A fixed +0.571 s audio offset sits between
the combined file and the raw audio tracks; the video itself starts on 013
frame 0.

**To re-export the same span in 360°**: load 013 and 014 together, trim nothing
on the left, trim 7053 frames (3:55.3) off the right.

## Human side — exact

Three measurements agree, so this is as firm as the dog side.

**The timeline.** `blackdetect` on `pet-vision-human.mp4` finds the two black
fillers, which gives every boundary (timeline is 30 fps, 2092.633 s):

| timeline | what |
| --- | --- |
| 0 – 70.133 | human-180-1 |
| 70.133 – 79.367 | black (9.233 s) |
| 79.367 – 1820.333 | human-180-2 |
| 1820.333 – 1830.933 | black (10.600 s) |
| 1830.933 – 2092.633 | human-180-3 |

**The sources**, with Studio's saved roughcut and the measured file length:

| export | source `.insv` | file | Studio trim | export length |
| --- | --- | ---: | --- | ---: |
| human-180-1 | `VID_20251004_183845_..._066` | 257.324 s | leftTrim 5607 fr = 187.085 s | 70.239 s |
| human-180-2 | `VID_20251004_184311_..._067` | 1740.973 s | none | 1740.973 s |
| human-180-3 | `VID_20251004_191224_..._068` | 490.457 s | rightTrim 2577 fr = 85.986 s | 404.471 s |

(`..._065` is unused.)

**The audio check.** Cross-correlating 066 and 068 against the combined file's
(dog) audio — both cameras recorded the same walk — gives a constant lag:

- timeline t ↔ **066 t = timeline + 187.14 s**, over timeline 5–65 s
- timeline t ↔ **067 t = timeline − 79.42 s**, over timeline 120–1560 s
- timeline t ↔ **068 t = timeline − 1830.98 s**, over timeline 1850–2110 s

Each lag is constant — 067's over 24 minutes — so nothing drifts and nothing was
re-timed. 187.14 s lands within 0.06 s of Studio's 187.085 s leftTrim, so CapCut
did not trim the head of human-180-1. 79.42 s is the timeline position of clip
2's first frame, which puts that frame at 067 t = 0.00; and 1830.98 puts clip 3's
first frame at 068 t = −0.05 s. All three heads are untrimmed.

### So, to re-export in 360°

| | source | from | to |
| --- | --- | ---: | ---: |
| 1 | `..._066.insv` | **03:07.14** (187.14 s) | **04:17.27** (end, 257.27 s) |
| 2 | `..._067.insv` | **00:00.00** | **29:00.97** (1740.97 s) |
| 3 | `..._068.insv` | **00:00.00** | **04:21.65** (261.65 s) |

with 9.233 s of black between 1 and 2, and 10.600 s between 2 and 3.

Nothing here is inferred: `..._067.insv` was pulled down from iCloud, measured
at 1740.973 s against the 1740.966 s the timeline gives clip 2, checked by audio,
and evicted again. All three clips are used in full apart from human-180-3,
which stops 142.8 s short of its export's end.

## The CapCut project is intact

`~/Movies/JianyingPro/User Data/Projects/com.lveditor.draft/pet-vision/`,
`tm_duration = 2092633333 µs`. Only the four media files are gone; they are not
in `~/.Trash` or iCloud's. Do not relink to re-exports of a different length —
CapCut re-cuts to the new duration and the alignment is lost.

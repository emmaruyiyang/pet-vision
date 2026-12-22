# pet-vision

What a walk looks like from 0.45 m instead of 1.6 m.

Two cameras recorded the same 35-minute walk at the same instants — one at human
eye height, one on a harness on the dog's back — and five people then watched four
minutes of it, from each height, on a Neon eye tracker. This repository holds the
analysis of both, and a site that plays the results back.

**→ [The visualisations](https://www.ruyiyang.com/pet-vision/)**

<sub>Served by GitHub Pages from <code>docs/</code> on <code>main</code>. The account's custom
domain means <code>emmaruyiyang.github.io/pet-vision/</code> redirects here.</sub>

| | |
| --- | --- |
| **Human / dog live AOI** | Five minutes of the walk, both viewpoints side by side, with composition, openness, obstacle cover, divergence and IMU motion advancing with the picture. |
| **Live gaze on the walk** | The four-minute walk at human or dog eye height, played with five participants' gaze on it: a moving heat map and each one's live scanpath. |

## What is here

| Path | What it holds |
| --- | --- |
| [`docs/`](docs/) | the published site — both pages, their data and the video. [`docs/README.md`](docs/README.md) explains how to run it locally and how to rebuild it |
| [`scripts/`](scripts/) | every script that produces a figure or a CSV, in run order. [`scripts/README.md`](scripts/README.md) |
| [`analysis/`](analysis/) | every CSV and figure the scripts write, one folder per study: |
| &emsp;[`aoi/`](analysis/aoi/) | the walk: the CSVs everything is drawn from, and the figures. [`analysis/aoi/README.md`](analysis/aoi/README.md) says what one row is, and which columns carry a warning |
| &emsp;[`imu/`](analysis/imu/) | 20 Hz body motion, and the walking stops found in it |
| &emsp;[`neon_v1/`](analysis/neon_v1/) | the five-participant Neon study: gaze height, gazed-at objects, scenes and synchrony |
| [`data/`](data/) | what the scripts read: |
| &emsp;`apriltags.jpg` | AprilTags tag36h11 0–23, the tags framed around the screen for the Neon sessions |
| &emsp;`pupil_eye_tracking/`, `questionnaire/`, `experiment_photo/` | on disk only: raw Neon recordings, and participants' surveys, interviews and photos (see below) |
| [`deliverable/`](deliverable/) | the final deck and the Assignment 3B PDF; the rendered videos are on Google Drive, linked from [`deliverable/README.md`](deliverable/README.md) |

## Read it with these in mind

**Small numbers.** One dog, one walk, five viewers. This is a pipeline running
end to end and a look at whether the manipulation did anything — not a result
about people or about dogs.

**`ground` excludes grass**, which ADE20K files under vegetation, and distances
ending `_cam` are in camera heights rather than metres. Far-field depth in this
data is not trustworthy; the near field is.

## What is not here

The raw capture is too large for a repository and is not in it: the Neon scene
and sensor video, the extracted frame pairs, and the full-length demo renders.
Participants' names, survey answers, interviews and session photos are kept out
because this repository is public. `.gitignore` lists all of these, with the
script that rebuilds each where one does. Everything the figures and the site
are drawn from — the CSVs — is in the repo.

To rerun the scripts: `uv venv && uv pip install -r requirements.txt` (Python 3.11).

---

SCI 6384 · Towards a New Science of Design · Harvard GSD

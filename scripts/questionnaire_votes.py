"""Count design-preference votes from the interview JSONs and draw them on the six designs.

    .venv/bin/python scripts/questionnaire_votes.py

Reads data/questionnaire/survey-*.json, skips the researcher's own pilot entry, and writes
data/questionnaire/design_votes.png. Every selection counts as one vote: two participants
picked two designs, so the votes add up to more than the number of participants.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
Q = ROOT / "data" / "questionnaire"
EXCLUDE = {"ruyi yang"}  # the researcher's pilot run, not a participant

SHORT = {
    1: "Dog parking bay\n+ tie-up ring",
    2: "Rest bench\n+ mini table & pet hook",
    3: "Stepped waiting seat\n(human above, dog below)",
    4: "Water refill station\n+ small dog chairs",
    5: "Dog plaque on table\n+ metal leash hook",
    6: "Pet drinking point\n+ leash post",
}


def load():
    rows = []
    for f in sorted(Q.glob("survey-*.json")):
        d = json.loads(f.read_text())
        if d["name"].strip().lower() in EXCLUDE:
            continue
        rows.append((d["name"].strip().capitalize(), [s["id"] for s in d["selected"]]))
    return rows


def main():
    rows = load()
    voters = {i: [n for n, ids in rows if i in ids] for i in range(1, 7)}
    n_people, n_votes = len(rows), sum(len(ids) for _, ids in rows)
    top = max(len(v) for v in voters.values())

    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10})
    fig, axes = plt.subplots(1, 6, figsize=(15, 5.6))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.80, bottom=0.17, wspace=0.08)

    for i, ax in zip(range(1, 7), axes):
        ax.imshow(Image.open(Q / "design_images" / f"design-{i}.jpg"))
        ax.set_xticks([]), ax.set_yticks([])
        k = len(voters[i])
        lead = k == top
        for s in ax.spines.values():
            s.set_color("#111" if lead else "#ddd")
            s.set_linewidth(2.5 if lead else 0.8)
        # vote badge, top-left of the plate
        ax.text(0.06, 0.95, str(k), transform=ax.transAxes, ha="left", va="top",
                fontsize=30, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.25", fc="#111" if lead else "#8a8a8a", ec="none"))
        ax.set_title(f"{i}", loc="left", fontsize=11, color="#8a8a8a", pad=4)
        ax.text(0.0, -0.03, SHORT[i], transform=ax.transAxes, ha="left", va="top",
                fontsize=10, color="#111", linespacing=1.3)
        ax.text(0.0, -0.17, ", ".join(voters[i]) if voters[i] else "no votes",
                transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
                color="#555" if voters[i] else "#aaa")

    fig.text(0.02, 0.95, "Which pet-friendly design works well?", fontsize=16, fontweight="medium")
    fig.text(0.02, 0.90, f"{n_votes} votes from {n_people} participants. Two of them picked two designs, "
             "so every pick counts as one vote; the researcher's pilot response is excluded.",
             fontsize=9.5, color="#666")
    out = Q / "design_votes.png"
    fig.savefig(out, dpi=200, facecolor="white")
    print(out, {i: len(v) for i, v in voters.items()})


if __name__ == "__main__":
    main()

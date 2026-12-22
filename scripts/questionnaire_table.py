"""Export the raw interview JSONs to one spreadsheet, one row per person.

    python scripts/questionnaire_table.py   # needs openpyxl (not in .venv)

Writes data/questionnaire/survey_raw.xlsx: name, the designs picked (as IDs, labels and one 0/1
column per design), and the open-ended answer exactly as transcribed. Nothing is edited or
translated. The researcher's own pilot run is kept but marked "pilot", and the vote totals
under the table count participants only.
"""
import json
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent.parent
Q = ROOT / "data" / "questionnaire"
PILOT = {"ruyi yang"}
TZ = ZoneInfo("America/New_York")
F = "Arial"


def local(iso):
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(TZ).replace(tzinfo=None)


def main():
    rows = [json.loads(f.read_text()) for f in Q.glob("survey-*.json")]
    rows.sort(key=lambda d: (d["name"].strip().lower() in PILOT, d["startedAt"]))
    # captions of all six designs, read from the form itself (the JSONs only carry picked ones)
    form = (Q / "survey_form.html").read_text()
    caps = [re.findall(r'"([^"]+)"', m) for m in re.findall(r"caps:\[(.*?)\]", form, re.S)]
    labels = {i + 1: (caps[0][i], caps[1][i]) for i in range(6)}

    wb = Workbook()
    ws = wb.active
    ws.title = "Raw data"
    head = (["Name", "Role", "Selected (IDs)", "Selected (designs)"]
            + [f"D{i}" for i in range(1, 7)]
            + ["Open-ended answer (raw transcript)", "Started (ET)", "Saved (ET)", "Language"])
    ws.append(head)

    for d in rows:
        ids = sorted(s["id"] for s in d["selected"])
        ws.append([
            d["name"].strip(),
            "pilot" if d["name"].strip().lower() in PILOT else "participant",
            ", ".join(map(str, ids)),
            "\n".join(f"{s['id']}. {s['label_en']}" for s in sorted(d["selected"], key=lambda s: s["id"])),
            *[1 if i in ids else 0 for i in range(1, 7)],
            d["notes"],
            local(d["startedAt"]),
            local(d["savedAt"]),
            d["language"],
        ])

    last = ws.max_row
    # vote totals, participants only
    ws.append([])
    tot = last + 2
    ws.cell(tot, 1, "Votes (participants)")
    for c in range(5, 11):
        col = get_column_letter(c)
        ws.cell(tot, c, f'=SUMIFS({col}2:{col}{last},$B$2:$B${last},"participant")')
    ws.cell(tot + 1, 1, "Note")
    ws.cell(tot + 1, 2, "D1–D6 = 1 if the person picked that design. Totals exclude the pilot row. "
            "Source: data/questionnaire/survey-*.json, exported by scripts/questionnaire_table.py.")

    # design key
    ws.cell(tot + 3, 1, "Design key")
    for i in range(1, 7):
        en, zh = labels.get(i, ("", ""))
        ws.cell(tot + 3 + i, 1, f"D{i}")
        ws.cell(tot + 3 + i, 2, en)
        ws.cell(tot + 3 + i, 4, zh)

    # styling
    thin = Side(style="thin", color="D9D9D9")
    for row in ws.iter_rows():
        for c in row:
            c.font = Font(name=F, size=10)
            c.alignment = Alignment(vertical="top", wrap_text=c.column in (4, 11))
    for c in ws[1]:
        c.font = Font(name=F, size=10, bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="333333")
        c.alignment = Alignment(vertical="center", horizontal="center" if 5 <= c.column <= 10 else "left")
    for r in range(2, last + 1):
        for c in range(1, len(head) + 1):
            ws.cell(r, c).border = Border(bottom=thin)
        for c in range(5, 11):
            ws.cell(r, c).alignment = Alignment(vertical="top", horizontal="center")
        for c in (12, 13):
            ws.cell(r, c).number_format = "yyyy-mm-dd hh:mm"
        if ws.cell(r, 2).value == "pilot":
            for c in range(1, len(head) + 1):
                ws.cell(r, c).font = Font(name=F, size=10, color="8A8A8A")
    for c in range(1, 11):
        ws.cell(tot, c).font = Font(name=F, size=10, bold=True)
        if c >= 5:
            ws.cell(tot, c).alignment = Alignment(horizontal="center")
    ws.cell(tot + 3, 1).font = Font(name=F, size=10, bold=True)
    ws.cell(tot + 1, 1).font = Font(name=F, size=10, bold=True)

    widths = {1: 12, 2: 11, 3: 10, 4: 42, **{c: 5 for c in range(5, 11)}, 11: 90, 12: 16, 13: 16, 14: 9}
    for c, w in widths.items():
        ws.column_dimensions[get_column_letter(c)].width = w
    ws.freeze_panes = "B2"

    wb.calculation.fullCalcOnLoad = True  # no cached values from openpyxl; let Excel/Numbers compute on open
    out = Q / "survey_raw.xlsx"
    wb.save(out)
    print(out)


if __name__ == "__main__":
    main()

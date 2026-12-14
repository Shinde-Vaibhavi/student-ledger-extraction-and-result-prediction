"""File 1/3 - Synthetic composite SPPU-style ledger generator (real-ledger layout).

Problem statement: SPPU Second Year Engineering (Semesters 3 and 4) results arrive as one composite PDF that mixes
all departments. Faculty must locate their own department's students by hand, which is slow and error prone, and
nobody is warned early about students likely to carry a backlog in Semester 4.
This system (1) extracts the records from the PDF, (2) validates them, (3) segregates them department-wise and
(4) predicts Semester 4 backlog risk from Semester 3 performance, shown in a Streamlit dashboard.

This file builds "sample_sppu_ledger.pdf" in the layout of the real S.E. (2024 Pattern) college ledger:
  * the same fixed 13-column marks grid + 6 right-side columns for every department
  * course code only (no course name), department suffix at the end (-AID, -COM, -CVL, -MEC)
  * open electives (OE-202-CE / OE-203-DM, OEL-221A) carry no home-department suffix
  * students are sorted department-wise (AID, COM, CVL, MEC), as in the real composite ledger
  * Sem 3 = 10 courses / 22 credits, Sem 4 = 11 courses / 22 credits
  * 'P' before passed marks in Sem 3, '*' in Sem 4, 'F' before failed marks
It also writes "sample_ledger_ground_truth.csv" (one row per student) to check extraction accuracy.
All students are synthetic. It contains no real student data.
"""
import csv

import numpy as np
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfgen import canvas

SEED = 2026
STUDENTS_PER_DEPT = 40          # 4 departments x 40 = 160 students
OUT_PDF = "sample_sppu_ledger.pdf"
OUT_CSV = "sample_ledger_ground_truth.csv"

# Department suffix -> branch line printed in the page header (in the order they appear in the ledger)
DEPTS = {
    "AID": "ARTIFICIAL INTELLIGENCE AND DATA SCIENCE(25)",
    "COM": "COMPUTER ENGINEERING(24)",
    "CVL": "CIVIL ENGINEERING(22)",
    "MEC": "MECHANICAL ENGINEERING(23)",
}

# Fixed 13-column marks grid, identical for every department: (header, max, min)
GRID = [("ISE", 30, 12), ("ESE", 70, 28), ("PR", 50, 20), ("OR", 25, 10), ("PR", 25, 10), ("TW", 25, 10),
        ("ISE", 15, 6), ("ESE", 35, 14), ("TW", 50, 20), ("ISE", 25, 10), ("TUT", 25, 10), ("OR", 50, 20),
        ("ISE", 50, 20)]

# Which grid columns a course uses (index into GRID)
TH100, TH50 = (0, 1), (6, 7)                      # ISE30+ESE70, ISE15+ESE35
PR50_TW25, PR25_TW50, PR25_TW25, OR25_TW25 = (2, 5), (4, 8), (4, 5), (3, 5)
TW25, TW50, OR25 = (5,), (8,), (3,)

GRADE_BANDS = [(90, "O", 10), (80, "A+", 9), (70, "A", 8), (60, "B+", 7), (55, "B", 6), (50, "C", 5), (40, "P", 4)]
TOTAL_CREDITS = 22
BORDERLINE_BAND = 3          # a "fragile" ESE pass sits between min and min + 3
PRACTICAL_FAIL_P = 0.03      # rare chance of failing a practical / term-work component
NO_SGPA = "---"              # printed instead of SGPA when the student has a backlog in that semester

FIRST = ["AARAV", "ISHAAN", "VIHAAN", "ADITYA", "ARJUN", "SAI", "KABIR", "RUDRA", "ANAY", "ATHARV", "ANANYA", "DIYA",
         "SANVI", "ISHITA", "MEERA", "KAVYA", "RIYA", "TANVI", "PRANAV", "OM", "SNEHA", "NIKHIL", "ROHAN", "PRIYA"]
LAST = ["PATIL", "DESHMUKH", "KULKARNI", "JOSHI", "SHINDE", "BHOIR", "NAPHADE", "GAIKWAD", "MORE", "PAWAR",
        "JADHAV", "KADAM", "DEOKAR", "THAKUR", "CHAVAN", "SALUNKHE", "GHARAT", "BHOSALE", "WAGH", "SHAH"]
MOTHER = ["SUNITA", "ANITA", "MANISHA", "REKHA", "SMITA", "VARSHA", "JYOTI", "SWATI", "MEENA", "KAVITA"]
SEM_WORD = {3: "Third", 4: "Fourth"}

# Page geometry (points). Courier 7.5 pt is 4.5 pt per character.
PAGE_W, PAGE_H = landscape(A4)
FONT, FS, LEAD = "Courier", 7.5, 11
CODE_X = 28
GRID_X = [128 + 37.5 * i for i in range(len(GRID))]                       # centres of the 13 mark columns
RIGHT_X = {"TOT": 615, "CRD": 655, "ERN": 692, "GRD": 727, "GP": 762, "CP": 797}
RIGHT_HEAD = {"TOT": ("TOT", ""), "CRD": ("CRD", ""), "ERN": ("ERN", "CRD"), "GRD": ("GRD", ""),
              "GP": ("GRD", "PNT"), "CP": ("CRD", "PNT")}
META_X = {"PRN": 28, "SEAT": 180, "NAME": 330, "MOTHER": 570}


def scheme(dept, sem, rng):
    """Course list for one semester: (course code, grid columns used, credits)."""
    s = dept
    if sem == 3:
        lab = PR25_TW50 if dept == "COM" else PR50_TW25
        oe = str(rng.choice(["OE-202-CE", "OE-203-DM"]))          # open elective: no home suffix
        out = [(f"PCC-201-{s}", TH100, 3), (f"PCC-202-{s}", TH100, 3), (f"PCC-203-{s}", TH100, 3),
               (f"PCC-204-{s}", lab, 2), (f"PCC-205-{s}", OR25_TW25, 1), (oe, TH50, 2),
               (f"MDM-221-{s}", TH100, 2), (f"EEM-231-{s}", TW25, 2), (f"VEC-232-{s}", TH50, 2),
               (f"CEP-241-{s}", OR25_TW25, 2)]
    else:
        c252, c253 = (2, 3) if dept == "AID" else (3, 2)
        out = [(f"PCC-251-{s}", TH100, 3), (f"PCC-252-{s}", TH100, c252), (f"PCC-253-{s}", TH100, c253),
               (f"PCC-254-{s}", PR25_TW25, 1), (f"PCC-255-{s}", OR25, 1), ("OEL-221A", TH50, 2),
               (f"MDM-271-{s}", TH100, 2), (f"VSE-281-{s}", PR25_TW25, 2), (f"AEC-282-{s}", TW50, 2),
               (f"EEM-283-{s}", TW25, 2), (f"VEC-284-{s}", TH50, 2)]
    assert sum(c for _, _, c in out) == TOTAL_CREDITS
    return out


def grade(pct):
    for lo, g, gp in GRADE_BANDS:
        if pct >= lo:
            return g, gp
    return "F", 0


def draw_mark(rng, idx, s):
    """One component mark. s is the student's semester form (higher = better)."""
    name, hi, _ = GRID[idx]
    base, slope, sd = (0.63, 0.11, 0.09) if name in ("ISE", "ESE") else (0.78, 0.06, 0.07)
    return int(np.clip(round(rng.normal((base + slope * s) * hi, sd * hi)), 0, hi))


def make_sem(rng, dept, sem, ability, borderline):
    s = 0.9 * ability + rng.normal(0, 0.30)     # semester form: ability + some luck
    rows = [{"code": code, "crd": crd, "marks": {i: draw_mark(rng, i, s) for i in comps}}
            for code, comps, crd in scheme(dept, sem, rng)]

    # Fragile passes: push 1-2 passed ESE marks to just above the minimum
    if borderline:
        theory = [r for r in rows if any(GRID[i][0] == "ESE" for i in r["marks"])]
        for j in rng.choice(len(theory), size=rng.integers(1, 3), replace=False):
            e = next(i for i in theory[j]["marks"] if GRID[i][0] == "ESE")
            lo = GRID[e][2]
            if theory[j]["marks"][e] >= lo:
                theory[j]["marks"][e] = int(rng.integers(lo, lo + BORDERLINE_BAND + 1))

    # Rare practical / term-work failure
    if rng.random() < PRACTICAL_FAIL_P:
        prac = [r for r in rows if all(GRID[i][0] not in ("ISE", "ESE") for i in r["marks"])]
        r = prac[rng.integers(len(prac))]
        i = list(r["marks"])[rng.integers(len(r["marks"]))]
        r["marks"][i] = int(rng.integers(GRID[i][2] // 2, GRID[i][2]))

    for r in rows:
        r["tot"] = sum(r["marks"].values())
        mx = sum(GRID[i][1] for i in r["marks"])
        failed = any(v < GRID[i][2] for i, v in r["marks"].items())
        r["grd"], r["gp"] = ("F", 0) if failed else grade(100 * r["tot"] / mx)
        r["ern"] = 0 if failed else r["crd"]
        r["cp"] = r["gp"] * r["ern"]
    cp = sum(r["cp"] for r in rows)
    back = sum(r["grd"] == "F" for r in rows)
    return {"rows": rows, "earned": sum(r["ern"] for r in rows), "total": TOTAL_CREDITS, "cp": cp,
            "backlogs": back, "sgpa": None if back else round(cp / TOTAL_CREDITS, 2)}


def build_students(seed=SEED, per_dept=STUDENTS_PER_DEPT):
    rng = np.random.default_rng(seed)
    students = []
    for dept in DEPTS:                      # built department by department -> ledger stays sorted by department
        for _ in range(per_dept):
            ability = rng.normal(0, 1)
            p_border = 1 / (1 + np.exp(1.2 * ability + 1.4))     # weaker students scrape through more often
            last = str(rng.choice(LAST))
            students.append({
                "dept": dept,
                "name": f"{rng.choice(FIRST)} {rng.choice(FIRST)} {last}",
                "mother": str(rng.choice(MOTHER)),
                "sems": {sem: make_sem(rng, dept, sem, ability, rng.random() < p_border) for sem in (3, 4)},
            })
    prns = rng.choice(np.arange(10_000_000, 99_999_999), size=len(students), replace=False)
    for k, st in enumerate(students):
        st["prn"] = f"72{prns[k]:08d}"
        st["seat"] = f"S4{k + 1:05d}"                            # seat numbers run in page order
    return students


def draw_student(c, st):
    y = PAGE_H - 28

    def put(text, x=CODE_X, centre=False, font=FONT, size=FS):
        c.setFont(font, size)
        (c.drawCentredString if centre else c.drawString)(x, y, text)

    # University header
    put("SAVITRIBAI PHULE PUNE UNIVERSITY", PAGE_W / 2, True, "Courier-Bold", 10)
    put("06-Aug-2026", PAGE_W - 85)
    for line in ("(FORMERLY UNIVERSITY OF PUNE)", "PUNE-411 007", "S.E. (2024 Pattern (NEP 2020))",
                 "College Ledger(Summer Session 2026)",
                 "PunCode :SYN0000000 College :[00] SYNTHETIC INSTITUTE OF TECHNOLOGY, PUNE",
                 f"Branch : {DEPTS[st['dept']]}"):
        y -= 10
        put(line, PAGE_W / 2, True)
    y -= 18

    # Column headers + MIN / MAX rows (second header line of ERN/GRD/CRD sits on the MIN row)
    for (name, _, _), x in zip(GRID, GRID_X):
        put(name, x, True)
    for k, x in RIGHT_X.items():
        put(RIGHT_HEAD[k][0], x, True)
    for lab, idx in (("MIN", 2), ("MAX", 1)):
        y -= 10
        put(lab, 98, True)
        for g, x in zip(GRID, GRID_X):
            put(f"{g[idx]:03d}", x, True)
        if lab == "MIN":
            for k, x in RIGHT_X.items():
                if RIGHT_HEAD[k][1]:
                    put(RIGHT_HEAD[k][1], x, True)
    y -= 10
    for x in GRID_X:
        put("------", x, True)
    for x in RIGHT_X.values():
        put("---", x, True)

    # Student block
    y -= 16
    put("MEDIUM OF INSTRUCTION: ENGLISH", PAGE_W / 2, True)
    y -= 8
    put("." * 175)
    y -= 13
    put(f"PRN: {st['prn']}", META_X["PRN"])
    put(f"SEAT NO.: {st['seat']}", META_X["SEAT"])
    put(f"NAME: {st['name']}", META_X["NAME"])
    put(f"Mother's Name :- {st['mother']}", META_X["MOTHER"])
    y -= LEAD
    for sem in (3, 4):
        s = st["sems"][sem]
        put(f"SEMESTER: {sem}")
        y -= LEAD
        sym = "P" if sem == 3 else "*"
        for r in s["rows"]:
            put(r["code"])
            for i, x in enumerate(GRID_X):
                if i in r["marks"]:
                    v = r["marks"][i]
                    put(f"{sym if v >= GRID[i][2] else 'F'} {v:03d}", x, True)
                else:
                    put("---", x, True)
            for k, val in (("TOT", f"{r['tot']:03d}"), ("CRD", r["crd"]), ("ERN", r["ern"]), ("GRD", r["grd"]),
                           ("GP", r["gp"]), ("CP", r["cp"])):
                put(str(val), RIGHT_X[k], True)
            y -= LEAD
        sg = NO_SGPA if s["sgpa"] is None else f"{s['sgpa']:.2f}"
        put(f"{SEM_WORD[sem]} Semester SGPA : {sg} Credits Earned/Total : {s['earned']}/{s['total']} "
            f"Total Credit Points: {s['cp']}")
        y -= LEAD

    s3, s4 = st["sems"][3], st["sems"][4]
    put(f"SECOND YEAR Total Credits Earned : {s3['earned'] + s4['earned']}/{2 * TOTAL_CREDITS}")
    y -= LEAD
    fmt = lambda v: NO_SGPA if v is None else f"{v:.2f}"
    put(f"SGPA: (3) {fmt(s3['sgpa'])}, (4) {fmt(s4['sgpa'])}")
    y -= 8
    put("." * 175)
    y -= 13
    put("MEDIUM OF INSTRUCTION: ENGLISH", PAGE_W / 2, True)

    y = 18
    put("SYNTHETIC TEST LEDGER - NOT AN OFFICIAL UNIVERSITY RECORD", PAGE_W / 2, True, size=6.5)
    c.showPage()


def render(students, path=OUT_PDF):
    c = canvas.Canvas(path, pagesize=(PAGE_W, PAGE_H))
    for st in students:
        draw_student(c, st)
    c.save()


def write_ground_truth(students, path=OUT_CSV):
    """Student metadata + true results, so extraction output can be checked against it."""
    cols = ["Page", "PRN", "Seat_No", "Name", "Mother_Name", "Dept_Code", "Branch",
            "Sem3_SGPA", "Sem3_Earned", "Sem3_Backlogs", "Sem4_SGPA", "Sem4_Earned", "Sem4_Backlogs",
            "Total_Earned", "Result"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for page, st in enumerate(students, 1):
            s3, s4 = st["sems"][3], st["sems"][4]
            w.writerow([page, st["prn"], st["seat"], st["name"], st["mother"], st["dept"], DEPTS[st["dept"]],
                        s3["sgpa"] if s3["sgpa"] is not None else "", s3["earned"], s3["backlogs"],
                        s4["sgpa"] if s4["sgpa"] is not None else "", s4["earned"], s4["backlogs"],
                        s3["earned"] + s4["earned"],
                        "All Clear" if s3["backlogs"] + s4["backlogs"] == 0 else "Backlog"])


if __name__ == "__main__":
    data = build_students()
    render(data)
    write_ground_truth(data)
    print(f"{OUT_PDF}: {len(data)} students, {len(data)} pages | ground truth: {OUT_CSV}")
    start = 1
    for dept in DEPTS:
        n = sum(st["dept"] == dept for st in data)
        print(f"  {dept}: pages {start}-{start + n - 1}")
        start += n
    for sem in (3, 4):
        n = sum(st["sems"][sem]["backlogs"] > 0 for st in data)
        print(f"Semester {sem}: {n}/{len(data)} students with backlogs ({100 * n / len(data):.0f}%)")
    clear = sum(st["sems"][3]["backlogs"] + st["sems"][4]["backlogs"] == 0 for st in data)
    print(f"All clear in both semesters: {clear}/{len(data)}")
    fragile = sum(GRID[i][2] <= v <= GRID[i][2] + BORDERLINE_BAND for st in data for s in st["sems"].values()
                  for r in s["rows"] for i, v in r["marks"].items() if GRID[i][0] == "ESE")
    print(f"Fragile ESE passes (min to min+{BORDERLINE_BAND}): {fragile}")

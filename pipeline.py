"""File 2/3 - Core engine: extraction, validation, departmental segregation and Semester 4 backlog-risk modelling.

Problem statement: SPPU Second Year Engineering (Semesters 3 and 4) results arrive as one composite PDF that mixes
all departments. Faculty must locate their own department's students by hand, which is slow and error prone, and
nobody is warned early about students likely to carry a backlog in Semester 4.
This module (1) extracts the records from the PDF using word coordinates, (2) validates them arithmetically,
(3) segregates them department-wise (CSV + SQLite) and (4) predicts Semester 4 backlog risk from Semester 3 data.

Ledger format read here (S.E. 2024 Pattern college ledger):
  * a 13-column marks grid (ISE, ESE, PR, OR, PR, TW, ISE, ESE, TW, ISE, TUT, OR, ISE) whose names repeat, so
    columns are kept by POSITION (index), never by name; then TOT, CRD, ERN CRD, GRD, GRD PNT, CRD PNT
  * one metadata line: PRN ... SEAT NO. ... NAME ... Mother's Name :- ...
  * course code only, e.g. PCC-201-AID; marks look like "P 028" (Sem 3), "* 027" (Sem 4), "F 022" (failed)

Department rule: a student's department comes ONLY from the suffix of their course codes (majority vote).
Open electives (OE-..., OEL-...) are left out of the vote. The printed "Branch :" line is never used, so the
pipeline still works when a page has no branch name, or no header at all (the last header seen is reused).

Command line: python pipeline.py sample_sppu_ledger.pdf
"""
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pdfplumber
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

DEPT_LABEL = {"AID": "AI&DS", "COM": "Computer", "CVL": "Civil", "MEC": "Mechanical"}
OPEN_ELECTIVES = {"OE", "OEL"}                 # course prefixes that carry no home-department suffix
GRID_NAMES = {"ISE", "ESE", "PR", "OR", "TW", "TUT"}
ALIASES = {"ISE/CCE": "ISE", "CCE": "ISE", "TOTAL": "TOT"}
RIGHT_KEYS = ["TOT", "CRD", "ERN", "GRD", "GP", "CP"]    # right-side columns, in printed order
FRAGILE_BAND = 3
THRESHOLD = 0.5
FEATURES = ["Credit_Retention_Velocity", "External_Theory_Margin", "Fragile_Clearance_Count",
            "Sem3_Avg_Internal_Pct", "Sem3_Avg_Practical_Pct"]

# PCC-201-AID, MDM-221-COM, OE-202-CE, OEL-221A, PCC201MEC, VSEC-281-CVL
COURSE_RE = re.compile(r"^([A-Z]{2,5})-?(\d{3})-?([A-Z]*)$")
MARK_RE = re.compile(r"^([PF*])?\s*(\d{1,3})$")
PRN_RE = re.compile(r"PRN\s*:\s*([0-9A-Z]{6,})")
SEAT_RE = re.compile(r"SEAT\s+NO\.?\s*:\s*(\S+)")
NAME_RE = re.compile(r"\bNAME\s*:\s*(.+?)(?:\s+Mother'?s\s+Name.*)?$")       # upper-case NAME only
MOTHER_RE = re.compile(r"Mother'?s\s+Name\s*:-?\s*(.*)$", re.IGNORECASE)
SEM_RE = re.compile(r"^SEMESTER\s*:\s*(\d+)")
SUM_RE = re.compile(r"SGPA\s*:\s*(-+|\d+(?:\.\d+)?)\s+Credits Earned/Total\s*:\s*(\d+)\s*/\s*(\d+)"
                    r"\s+Total Credit Points\s*:?\s*(\d+)")
YEAR_RE = re.compile(r"SECOND YEAR.*Total Credits Earned\s*:\s*(\d+)\s*/\s*(\d+)")


# ---------------------------------------------------------------- page geometry helpers
def cluster_rows(words, tol=2.5):
    """Group words into printed lines by their vertical position."""
    rows = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if rows and abs(w["top"] - rows[-1][0]) <= tol:
            rows[-1][1].append(w)
        else:
            rows.append([w["top"], [w]])
    return [sorted(r[1], key=lambda w: w["x0"]) for r in rows]


def centre(w):
    return (w["x0"] + w["x1"]) / 2


def parse_header(row):
    """Column header line -> layout: grid columns by position + right-side columns. None if not a header."""
    texts = [ALIASES.get(w["text"].upper(), w["text"].upper()) for w in row]
    if "TOT" not in texts:
        return None
    t = texts.index("TOT")
    grid = [(texts[i], centre(row[i])) for i in range(t) if texts[i] in GRID_NAMES]
    if len(grid) < 2 or "ESE" not in {n for n, _ in grid}:
        return None
    right = {k: centre(w) for k, w in zip(RIGHT_KEYS, row[t:])}
    gap = grid[1][1] - grid[0][1]
    return {"names": [n for n, _ in grid], "x": [x for _, x in grid], "right": right,
            "left": grid[0][1] - gap / 2,                         # anything left of this is code / label
            "min": [None] * len(grid), "max": [None] * len(grid)}


def assign(words, layout):
    """Put each word in its nearest column. Keys: grid index (int) or right-side key (str)."""
    centres = list(enumerate(layout["x"])) + list(layout["right"].items())
    cells = {}
    for w in words:
        key = min(centres, key=lambda kc: abs(kc[1] - centre(w)))[0]
        cells.setdefault(key, []).append(w["text"])
    return {k: " ".join(v) for k, v in cells.items()}


def mark(cell):
    """'P 028' -> ('P', 28); '---' or empty -> (None, None)."""
    m = MARK_RE.match(cell.strip()) if cell else None
    return (m.group(1), int(m.group(2))) if m else (None, None)


def num(cell):
    return mark(cell)[1]


def dept_of(code):
    """Department suffix from a course code; None for open electives or codes without a suffix."""
    m = COURSE_RE.match(code)
    if not m or m.group(1) in OPEN_ELECTIVES or len(m.group(3)) < 2:
        return None
    return m.group(3)


def parse_course_row(row, layout):
    cells = assign([w for w in row[1:] if centre(w) >= layout["left"]], layout)
    marks, flags = {}, {}
    for i in range(len(layout["x"])):
        f, v = mark(cells.get(i))
        if v is not None:
            marks[i], flags[i] = v, f
    code = row[0]["text"]
    return {"Code": code, "Dept_Code": dept_of(code), "marks": marks, "flags": flags,
            "TOT": num(cells.get("TOT")), "CRD": num(cells.get("CRD")), "ERN": num(cells.get("ERN")),
            "GRD": cells.get("GRD"), "GP": num(cells.get("GP")), "CP": num(cells.get("CP"))}


# ---------------------------------------------------------------- extraction
def read_ledger(pdf_path, progress=None):
    students, layout, cur, sem = {}, None, None, None
    with pdfplumber.open(pdf_path) as pdf:
        total = len(pdf.pages)
        for pi, page in enumerate(pdf.pages, 1):
            words = page.extract_words(x_tolerance=1.5, y_tolerance=2)
            for row in cluster_rows(words):
                text = " ".join(w["text"] for w in row)
                found = parse_header(row)
                if found:                      # new header -> new layout; otherwise the last one is reused
                    layout = found
                    continue
                if layout and row[0]["text"] in ("MIN", "MAX"):
                    cells = assign([w for w in row[1:] if centre(w) >= layout["left"]], layout)
                    key = "min" if row[0]["text"] == "MIN" else "max"
                    for i in range(len(layout["x"])):
                        v = num(cells.get(i))
                        if v is not None:
                            layout[key][i] = v
                    continue
                m = PRN_RE.search(text)
                if m:
                    prn = m.group(1)
                    seat, name, mother = SEAT_RE.search(text), NAME_RE.search(text), MOTHER_RE.search(text)
                    cur = students.setdefault(prn, {
                        "prn": prn, "seat": seat.group(1) if seat else "", "name": name.group(1).strip() if name else "",
                        "mother": mother.group(1).strip() if mother else "", "page": pi, "rows": [], "summary": {},
                        "year_earned": None, "layout": layout})
                    sem = None
                    continue
                if cur is None:
                    continue
                m = SEM_RE.match(text)
                if m:
                    sem = int(m.group(1))
                    continue
                m = SUM_RE.search(text)
                if m and sem is not None:
                    cur["summary"][sem] = {"sgpa": np.nan if m.group(1).startswith("-") else float(m.group(1)),
                                           "earned": int(m.group(2)), "total": int(m.group(3)), "cp": int(m.group(4))}
                    continue
                m = YEAR_RE.search(text)
                if m:
                    cur["year_earned"] = int(m.group(1))
                    sem = None                 # footer closes the student block (stops header lines like
                    continue                   # "PUNE-411 007" on the next page being read as a course)
                if layout and sem is not None and len(row) >= 4 and COURSE_RE.match(row[0]["text"]):
                    rec = parse_course_row(row, layout)
                    rec["Sem"] = sem
                    cur["rows"].append(rec)
            if progress:
                progress(pi, total)
    return list(students.values())


def decide_department(rows):
    """Majority vote over course-code suffixes, open electives excluded. Returns (dept, share_of_votes)."""
    votes = Counter(r["Dept_Code"] for r in rows if r["Dept_Code"])
    if not votes:
        return "UNK", 0.0
    dept, n = votes.most_common(1)[0]
    return dept, n / sum(votes.values())


# ---------------------------------------------------------------- validation
def validate(students):
    issues = []

    def flag(st, sem, code, kind, detail):
        issues.append({"PRN": st["prn"], "Name": st["name"], "Sem": sem, "Course": code, "Issue": kind, "Detail": detail})

    for st in students:
        lay = st["layout"] or {"names": [], "min": [], "max": []}
        mins, maxs, names = lay["min"], lay["max"], lay["names"]
        dept, share = decide_department(st["rows"])
        if dept == "UNK":
            flag(st, "", "", "DEPT_UNKNOWN", "no course code carries a department suffix")
        elif share < 1:
            flag(st, "", "", "DEPT_CODE_CONFLICT", f"course codes disagree; {dept} chosen with {share:.0%} of votes")
        for r in st["rows"]:
            if None in (r["TOT"], r["CRD"], r["ERN"], r["GRD"], r["GP"]):
                flag(st, r["Sem"], r["Code"], "UNREADABLE_ROW", "a total, credit, grade or grade-point cell is empty")
                continue
            if r["marks"] and sum(r["marks"].values()) != r["TOT"]:
                flag(st, r["Sem"], r["Code"], "TOTAL_MISMATCH",
                     f"marks add to {sum(r['marks'].values())}, printed total {r['TOT']}")
            for i, v in r["marks"].items():
                if i < len(maxs) and maxs[i] is not None and v > maxs[i]:
                    flag(st, r["Sem"], r["Code"], "OUT_OF_RANGE", f"{names[i]} {v} exceeds maximum {maxs[i]}")
                if i < len(mins) and mins[i] is not None and r["flags"].get(i):
                    if (r["flags"][i] == "F") != (v < mins[i]):
                        flag(st, r["Sem"], r["Code"], "FAIL_SYMBOL_MISMATCH",
                             f"{names[i]} {v} marked '{r['flags'][i]}' but minimum is {mins[i]}")
            below = any(i < len(mins) and mins[i] is not None and v < mins[i] for i, v in r["marks"].items())
            if below and r["GRD"] != "F":
                flag(st, r["Sem"], r["Code"], "MINIMUM_NOT_ENFORCED", f"component below minimum but grade {r['GRD']}")
            if r["ERN"] != (0 if r["GRD"] == "F" else r["CRD"]):
                flag(st, r["Sem"], r["Code"], "CREDIT_MISMATCH", f"grade {r['GRD']}, credits {r['CRD']}, earned {r['ERN']}")
            if r["CP"] is not None and r["CP"] != r["GP"] * r["ERN"]:
                flag(st, r["Sem"], r["Code"], "CREDIT_POINT_ROW_MISMATCH",
                     f"{r['GP']} x {r['ERN']} = {r['GP'] * r['ERN']}, printed {r['CP']}")
        earned_all = 0
        for sem in sorted({r["Sem"] for r in st["rows"]}):
            rs = [r for r in st["rows"] if r["Sem"] == sem and r["GRD"] is not None]
            crd, ern = sum(r["CRD"] or 0 for r in rs), sum(r["ERN"] or 0 for r in rs)
            cp, back = sum((r["GP"] or 0) * (r["ERN"] or 0) for r in rs), sum(r["GRD"] == "F" for r in rs)
            earned_all += ern
            s = st["summary"].get(sem)
            if s is None:
                flag(st, sem, "", "SUMMARY_MISSING", "semester summary line not found")
                continue
            if (s["earned"], s["total"]) != (ern, crd):
                flag(st, sem, "", "CREDIT_TALLY_MISMATCH", f"rows give {ern}/{crd}, summary {s['earned']}/{s['total']}")
            if s["cp"] != cp:
                flag(st, sem, "", "CREDIT_POINTS_MISMATCH", f"rows give {cp}, summary {s['cp']}")
            if np.isnan(s["sgpa"]) and back == 0:
                flag(st, sem, "", "SGPA_MISSING", "no backlog but SGPA is not printed")
            elif not np.isnan(s["sgpa"]) and back > 0:
                flag(st, sem, "", "SGPA_WITH_BACKLOG", f"SGPA printed with {back} failed subject(s)")
            elif not np.isnan(s["sgpa"]) and crd and abs(round(cp / crd, 2) - s["sgpa"]) > 0.005:
                flag(st, sem, "", "SGPA_MISMATCH", f"computed {cp / crd:.2f}, printed {s['sgpa']:.2f}")
        if st["year_earned"] is not None and st["year_earned"] != earned_all:
            flag(st, "", "", "YEAR_TOTAL_MISMATCH", f"rows give {earned_all}, footer {st['year_earned']}")
    return pd.DataFrame(issues, columns=["PRN", "Name", "Sem", "Course", "Issue", "Detail"])


# ---------------------------------------------------------------- tables
def pct(rows, layout, keep):
    """Average percentage of max over the grid columns whose name passes keep(name)."""
    vals = [v / layout["max"][i] * 100 for r in rows for i, v in r["marks"].items()
            if keep(layout["names"][i]) and layout["max"][i]]
    return float(np.mean(vals)) if vals else np.nan


def student_frame(students):
    recs = []
    for order, st in enumerate(students):
        dept, share = decide_department(st["rows"])
        lay = st["layout"]
        rec = {"PRN": st["prn"], "Seat_No": st["seat"], "Name": st["name"], "Mother_Name": st["mother"],
               "Dept_Code": dept, "Department": DEPT_LABEL.get(dept, dept), "Dept_Vote_Share": round(share, 2),
               "Page": st["page"], "Order": order}
        for sem in (3, 4):
            rs = [r for r in st["rows"] if r["Sem"] == sem]
            p = f"Sem{sem}_"
            rec[p + "SGPA"] = st["summary"].get(sem, {}).get("sgpa", np.nan)
            rec[p + "Earned"] = sum(r["ERN"] or 0 for r in rs) if rs else np.nan
            rec[p + "Attempted"] = sum(r["CRD"] or 0 for r in rs) if rs else np.nan
            rec[p + "Backlogs"] = sum(r["GRD"] == "F" for r in rs) if rs else np.nan

        # Semester 3 features (ESE columns have different scales, so margins are in % of the column maximum)
        s3 = [r for r in st["rows"] if r["Sem"] == 3]
        ese = [(v, lay["min"][i], lay["max"][i]) for r in s3 for i, v in r["marks"].items()
               if lay["names"][i] == "ESE" and lay["min"][i] is not None and lay["max"][i]]
        rec["Credit_Retention_Velocity"] = (rec["Sem3_Earned"] / rec["Sem3_Attempted"]
                                            if rec["Sem3_Attempted"] else np.nan)
        rec["External_Theory_Margin"] = float(np.mean([(v - lo) / hi * 100 for v, lo, hi in ese])) if ese else np.nan
        rec["Fragile_Clearance_Count"] = sum(lo <= v <= lo + FRAGILE_BAND for v, lo, _ in ese)
        rec["Sem3_Avg_Internal_Pct"] = pct(s3, lay, lambda n: n == "ISE")
        rec["Sem3_Avg_Practical_Pct"] = pct(s3, lay, lambda n: n not in ("ISE", "ESE"))

        latest = rec["Sem4_Backlogs"] if not pd.isna(rec["Sem4_Backlogs"]) else rec["Sem3_Backlogs"]
        rec["Result"] = "N/A" if pd.isna(latest) else ("Pass" if latest == 0 else "Fail")
        recs.append(rec)
    return pd.DataFrame(recs)


def grid_labels(layout):
    """Mark-column labels as printed in the ledger, e.g. 'ISE 30', 'ESE 70', 'PR 50' (column name + maximum)."""
    labels = [f"{n} {mx}" if mx else f"{n}_{i + 1}" for i, (n, mx) in enumerate(zip(layout["names"], layout["max"]))]
    return labels if len(set(labels)) == len(labels) else [f"{n}_{i + 1}" for i, n in enumerate(layout["names"])]


def subject_frame(students):
    """One row per course per student. Mark columns stay in ledger order; unused ones are empty."""
    recs = []
    for st in students:
        if st["layout"] is None:
            continue
        labels = grid_labels(st["layout"])
        for r in st["rows"]:
            marks = {lab: r["marks"].get(i) for i, lab in enumerate(labels)}
            recs.append({"PRN": st["prn"], "Sem": r["Sem"], "Code": r["Code"], "Dept_Code": r["Dept_Code"],
                         **marks, "TOT": r["TOT"], "CRD": r["CRD"], "ERN": r["ERN"], "GRD": r["GRD"],
                         "GP": r["GP"], "CP": r["CP"]})
    return pd.DataFrame(recs)


def save_departments(frames, out_dir, subjects=None, issues=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(out / "ledger.db")
    try:
        for code, d in frames.items():
            d.to_csv(out / f"department_{code}.csv", index=False)
            d.to_sql(f"dept_{code}", con, if_exists="replace", index=False)
        if subjects is not None:
            subjects.to_sql("subjects", con, if_exists="replace", index=False)
        if issues is not None:
            issues.to_sql("validation_issues", con, if_exists="replace", index=False)
        con.commit()
    finally:
        con.close()


def extract_and_segregate(pdf_path, out_dir="output", progress=None, save=True):
    students = read_ledger(pdf_path, progress)
    if not students:
        raise ValueError("No student records were found in this PDF.")
    if all(st["layout"] is None for st in students):
        raise ValueError("No column header row (ISE ... ESE ... TOT) was found, so marks cannot be placed.")
    df = student_frame(students)
    frames = {code: g.reset_index(drop=True) for code, g in df.groupby("Dept_Code")}
    subjects, issues = subject_frame(students), validate(students)
    if save:
        save_departments(frames, out_dir, subjects, issues)
    return frames, subjects, issues


# ---------------------------------------------------------------- risk model
def train_and_predict(df, model_path="output/risk_model.joblib"):
    d = df.copy()
    X = d[FEATURES].astype(float)
    X = X.fillna(X.median()).fillna(0)
    labelled = d["Sem4_Backlogs"].notna()
    y = (d.loc[labelled, "Sem4_Backlogs"] > 0).astype(int)
    prob, metrics = pd.Series(np.nan, index=d.index), {}
    if labelled.sum() >= 20 and y.sum() >= 3 and (len(y) - y.sum()) >= 3:
        model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=42)
        folds = StratifiedKFold(int(min(5, y.sum(), len(y) - y.sum())), shuffle=True, random_state=42)
        oof = cross_val_predict(model, X[labelled], y, cv=folds, method="predict_proba")[:, 1]
        prob[labelled] = oof
        model.fit(X[labelled], y)
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
        p, r, f, _ = precision_recall_fscore_support(y, oof >= THRESHOLD, average="binary", zero_division=0)
        metrics = {"n_labelled": int(labelled.sum()), "n_at_risk": int(y.sum()), "precision": float(p),
                   "recall": float(r), "f1": float(f), "roc_auc": float(roc_auc_score(y, oof))}
    elif Path(model_path).exists():
        model = joblib.load(model_path)
    else:
        raise ValueError("Training needs at least 20 students with Semester 4 results (3 or more with a backlog). "
                         "Run a ledger that contains both semesters once so the model can be trained and saved.")
    rest = prob.isna()
    if rest.any():
        prob[rest] = model.predict_proba(X[rest])[:, 1]
    d["Risk_Probability"] = prob.round(3)
    d["Risk_Status"] = np.where(prob >= THRESHOLD, "At-Risk", "Safe")
    return d, metrics


def run_pipeline(pdf_path, out_dir="output", progress=None):
    frames, subjects, issues = extract_and_segregate(pdf_path, out_dir, progress, save=False)
    scored, metrics = train_and_predict(pd.concat(frames.values(), ignore_index=True), str(Path(out_dir) / "risk_model.joblib"))
    scored = scored.sort_values(["Dept_Code", "Order"]).reset_index(drop=True)      # keep ledger order
    save_departments({c: g.reset_index(drop=True) for c, g in scored.groupby("Dept_Code")}, out_dir, subjects, issues)
    return scored, issues, metrics, subjects


if __name__ == "__main__":
    result, flags, m, _ = run_pipeline(sys.argv[1] if len(sys.argv) > 1 else "sample_sppu_ledger.pdf")
    print(result.groupby("Department")["Risk_Status"].value_counts().unstack(fill_value=0))
    print(f"{len(result)} students, {len(flags)} validation flags")
    if len(flags):
        print(flags["Issue"].value_counts())
    print(m)
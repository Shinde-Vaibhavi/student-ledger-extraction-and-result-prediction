"""File 3/3 - Streamlit dashboard for the Student Ledger Extraction, Departmental Segregation and Result Prediction System.

Problem statement: SPPU Second Year Engineering (Semesters 3 and 4) results arrive as one composite PDF that mixes
all departments. Faculty must locate their own department's students by hand, which is slow and error prone, and
nobody is warned early about students likely to carry a backlog in Semester 4.
This dashboard extracts and validates the ledger, segregates it by department and flags Semester 4 backlog risk.
Click a student in the table to open their individual ledger (subject-wise marks + the original PDF page),
download it as a 1-page PDF and send it on WhatsApp.

Run: streamlit run app.py
"""
import hashlib
import io
import re
import tempfile
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import pdfplumber
import pypdfium2 as pdfium
import streamlit as st

from pipeline import DEPT_LABEL, run_pipeline

PROBLEM = ("Problem statement: SPPU Second Year (Semesters 3 and 4) results come as one composite PDF covering every "
           "department. Faculty must find their own students by hand, which is slow and error prone, and there is no "
           "early warning for students likely to carry a backlog in Semester 4. This tool extracts and validates the "
           "ledger, segregates it by department and predicts Semester 4 backlog risk from Semester 3 performance.")
SHOW = ["PRN", "Seat_No", "Name", "Department", "Sem3_SGPA", "Sem3_Backlogs", "Sem4_SGPA", "Sem4_Backlogs", "Result",
        "Risk_Status", "Risk_Probability"]
HELPER_COLS = ["Order"]          # internal sort key, left out of the CSV download
RIGHT_COLS = ["TOT", "CRD", "ERN", "GRD", "GP", "CP"]
RIGHT_NAMES = {"ERN": "ERN CRD", "GP": "GRD PNT", "CP": "CRD PNT"}
SGPA_COLS = ["Sem3_SGPA", "Sem4_SGPA"]

st.set_page_config(page_title="SPPU Ledger Extraction and Risk Prediction", layout="wide")
st.title("Student Ledger Extraction & Result Prediction System")
st.info(PROBLEM)

upload = st.file_uploader("Upload the composite ledger PDF (for example sample_sppu_ledger.pdf)", type=["pdf"])
if upload is not None and st.button("Extract, validate and predict", type="primary"):
    data = upload.getvalue()
    pdf_path = Path(tempfile.mkdtemp()) / "ledger.pdf"
    pdf_path.write_bytes(data)
    bar = st.progress(0.0, text="Reading pages")
    try:
        scored, issues, metrics, subjects = run_pipeline(
            str(pdf_path), "output", lambda i, n: bar.progress(i / n, text=f"Reading page {i} of {n}"))
    except Exception as exc:
        bar.empty()
        st.error(f"Could not process this PDF: {exc}")
        st.stop()
    bar.empty()
    st.session_state["result"] = {"file": upload.name, "id": hashlib.md5(data).hexdigest()[:8], "pdf": data,
                                  "scored": scored, "issues": issues, "metrics": metrics, "subjects": subjects}

res = st.session_state.get("result")
if res is None:
    st.stop()

scored, issues, metrics, subjects = res["scored"], res["issues"], res["metrics"], res["subjects"]
labels = [DEPT_LABEL.get(c, c) for c in sorted(scored["Dept_Code"].unique())]
choice = st.selectbox("Department", ["All Departments"] + labels)
view = (scored if choice == "All Departments" else scored[scored["Department"] == choice]).reset_index(drop=True)
view_issues = issues[issues["PRN"].isin(view["PRN"])]

st.caption(f"Showing results for {res['file']} ({res['id']})")
c1, c2, c3 = st.columns(3)
c1.metric("Total Enrolled", len(view))
c2.metric("Department Passing %", f"{(view['Result'] == 'Pass').mean() * 100:.1f}%" if len(view) else "-")
c3.metric("High-Risk Students", int((view["Risk_Status"] == "At-Risk").sum()))


def tint(row):
    style = ("background-color:#f8d7da;color:#58151c" if row["Risk_Status"] == "At-Risk"
             else "background-color:#d1e7dd;color:#0a3622")
    return [style] * len(row)


def red_if_missing(col):
    # Missing SGPA (backlog in that semester) is shown as --- in bold red so it stands out
    return ["color:#c00000;font-weight:bold" if v == "---" else "" for v in col]


def sgpa_text(v):
    v = pd.to_numeric(v, errors="coerce")
    return "---" if pd.isna(v) else f"{v:.2f}"


shown = view[SHOW].copy()
for col in SGPA_COLS:
    # Turn SGPA into text ourselves, so an empty SGPA becomes "---" and Streamlit does not show a faded "None"
    shown[col] = shown[col].map(sgpa_text)
styled = (shown.style.apply(tint, axis=1)
          .apply(red_if_missing, subset=SGPA_COLS)
          .format({"Sem3_Backlogs": "{:.0f}", "Sem4_Backlogs": "{:.0f}", "Risk_Probability": "{:.2f}"}, na_rep="---"))

st.caption("Click a row to open that student's ledger below.")
try:
    event = st.dataframe(styled, hide_index=True, on_select="rerun", selection_mode="single-row",
                         key=f"table_{choice}")      # key per department, so the selection resets on switch
except TypeError:                                    # Streamlit older than 1.35 has no row selection
    st.dataframe(styled, hide_index=True)
    event = None
st.caption("SGPA shows --- when the student carries a backlog in that semester, as printed in the ledger.")

st.download_button(f"Download {choice} records (CSV)",
                   view.drop(columns=HELPER_COLS, errors="ignore").to_csv(index=False).encode("utf-8"),
                   file_name=f"{choice.lower().replace(' ', '_')}_records.csv", mime="text/csv")


# ---------------------------------------------------------------- individual student ledger
@st.cache_data(show_spinner=False)
def page_pdf(pdf_bytes, page_no):
    """Copy one page of the uploaded ledger PDF into a new 1-page PDF (the student's ledger copy)."""
    src, new = pdfium.PdfDocument(pdf_bytes), pdfium.PdfDocument.new()
    new.import_pages(src, [page_no - 1])
    buf = io.BytesIO()
    new.save(buf)
    return buf.getvalue()


def whatsapp_number(text):
    """Keep digits only; a 10-digit Indian mobile gets the 91 country code. None if it doesn't look valid."""
    digits = re.sub(r"\D", "", text or "").lstrip("0")
    if len(digits) == 10:
        digits = "91" + digits
    return digits if 11 <= len(digits) <= 15 else None


def share_message(stu):
    lines = [f"Result ledger: {stu['Name']}", f"PRN: {stu['PRN']} | Seat No.: {stu['Seat_No']} | {stu['Department']}"]
    for sem in (3, 4):
        if pd.notna(stu[f"Sem{sem}_Earned"]):
            lines.append(f"Semester {sem}: SGPA {sgpa_text(stu[f'Sem{sem}_SGPA'])}, credits "
                         f"{stu[f'Sem{sem}_Earned']:.0f}/{stu[f'Sem{sem}_Attempted']:.0f}, "
                         f"backlogs {stu[f'Sem{sem}_Backlogs']:.0f}")
    lines.append(f"Result: {stu['Result']}")
    lines.append("The ledger copy (PDF) is attached.")
    return "\n".join(lines)


@st.cache_data(show_spinner=False)
def page_png(pdf_bytes, page_no, resolution=110):
    """Render one page of the uploaded ledger PDF as a PNG image."""
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        img = pdf.pages[page_no - 1].to_image(resolution=resolution).original
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def ledger_table(rows):
    """Subject-wise marks for one semester, in ledger column order; mark columns this student never uses are hidden."""
    mark_cols = [c for c in rows.columns if c not in ("PRN", "Sem", "Code", "Dept_Code", *RIGHT_COLS)]
    t = rows[["Code", *mark_cols, *RIGHT_COLS]].rename(columns={"Code": "Course Code", **RIGHT_NAMES})
    return t


def fail_red(row):
    return ["background-color:#f8d7da;color:#58151c" if row["GRD"] == "F" else ""] * len(row)


picked = event.selection.rows if event and event.selection else []
if event is None:                                    # fallback for old Streamlit: pick from a list instead
    opts = ["-"] + [f"{r.Seat_No} | {r.Name}" for r in view.itertuples()]
    pos = opts.index(st.selectbox("Open a student's ledger", opts)) - 1
    picked = [pos] if pos >= 0 else []
if picked:
    stu = view.iloc[picked[0]]
    mine = subjects[subjects["PRN"] == stu["PRN"]]
    used = [c for c in mine.columns if c not in ("PRN", "Sem", "Code", "Dept_Code") and mine[c].notna().any()]
    mine = mine[["PRN", "Sem", "Code", "Dept_Code", *used]]

    st.divider()
    st.subheader(f"Student ledger: {stu['Name']}")
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(f"**PRN**  \n{stu['PRN']}")
    m2.markdown(f"**Seat No.**  \n{stu['Seat_No']}")
    m3.markdown(f"**Mother's Name**  \n{stu['Mother_Name'] or '-'}")
    m4.markdown(f"**Department**  \n{stu['Department']} (from course codes)")

    # ---- download the ledger copy + share on WhatsApp
    page = int(stu["Page"])
    safe_name = re.sub(r"[^A-Za-z0-9]+", "_", str(stu["Name"])).strip("_")
    with st.expander("Download / send ledger copy on WhatsApp", expanded=True):
        st.download_button("1. Download ledger copy (PDF)", page_pdf(res["pdf"], page),
                           file_name=f"{stu['Seat_No']}_{safe_name}_ledger.pdf", mime="application/pdf",
                           key=f"dl_{stu['PRN']}")
        number = st.text_input("2. WhatsApp number (student or parent)", placeholder="e.g. 9876543210 or +91 98765 43210",
                               key=f"num_{stu['PRN']}")
        message = st.text_area("Message", share_message(stu), height=150, key=f"msg_{stu['PRN']}")
        phone = whatsapp_number(number)
        if number and not phone:
            st.error("That doesn't look like a valid number. Use 10 digits, or the country code + number.")
        st.link_button("3. Open WhatsApp", f"https://wa.me/{phone}?text={quote(message)}" if phone else "https://wa.me/",
                       disabled=not phone, type="primary")
        st.caption("WhatsApp opens with this message to that number. Attach the downloaded PDF (📎 → Document) "
                   "and press send. Check the number first: results are personal data.")

    tab_marks, tab_pdf = st.tabs(["Subject-wise marks", "Original ledger page"])
    with tab_marks:
        for sem in (3, 4):
            rows = mine[mine["Sem"] == sem]
            if rows.empty:
                continue
            st.markdown(f"**Semester {sem}**")
            table = ledger_table(rows)
            fmt = {c: "{:.0f}" for c in table.columns if c not in ("Course Code", "GRD")}
            st.dataframe(table.style.apply(fail_red, axis=1).format(fmt, na_rep="---"), hide_index=True)
            earned, total = stu[f"Sem{sem}_Earned"], stu[f"Sem{sem}_Attempted"]
            st.caption(f"SGPA: {sgpa_text(stu[f'Sem{sem}_SGPA'])}  |  Credits Earned/Total: {earned:.0f}/{total:.0f}  "
                       f"|  Total Credit Points: {rows['CP'].fillna(0).sum():.0f}  |  Backlogs: "
                       f"{stu[f'Sem{sem}_Backlogs']:.0f}")
        year = stu[["Sem3_Earned", "Sem4_Earned"]].sum()
        st.markdown(f"**Second Year Total Credits Earned:** {year:.0f}/44  ·  **Result:** {stu['Result']}  ·  "
                    f"**Sem 4 risk:** {stu['Risk_Status']} ({stu['Risk_Probability']:.2f})")
        own = issues[issues["PRN"] == stu["PRN"]]
        if not own.empty:
            st.warning(f"{len(own)} validation flag(s) for this student")
            st.dataframe(own, hide_index=True)
    with tab_pdf:
        st.caption(f"Page {page} of the uploaded PDF (the page where this student's PRN appears).")
        st.image(page_png(res["pdf"], page))
else:
    st.caption("No student selected.")

st.divider()
if metrics:
    st.caption(f"Risk model check on {metrics['n_labelled']} students with Semester 4 results "
               f"({metrics['n_at_risk']} with a backlog), cross-validated: precision {metrics['precision']:.2f}, "
               f"recall {metrics['recall']:.2f}, F1 {metrics['f1']:.2f}, ROC-AUC {metrics['roc_auc']:.2f}.")
if view_issues.empty:
    st.success("Validation: all total, credit and SGPA checks passed for the selected records.")
else:
    with st.expander(f"Validation flags ({len(view_issues)})", expanded=True):
        st.dataframe(view_issues, hide_index=True)
"""File 3/3 - Streamlit dashboard for the Student Ledger Extraction, Departmental Segregation and Result Prediction System.

Problem statement: SPPU Second Year Engineering (Semesters 3 and 4) results arrive as one composite PDF that mixes
all departments. Faculty must locate their own department's students by hand, which is slow and error prone, and
nobody is warned early about students likely to carry a backlog in Semester 4.
This dashboard extracts and validates the ledger, segregates it by department and flags Semester 4 backlog risk.

Run: streamlit run app.py
"""
import hashlib
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from pipeline import DEPT_LABEL, run_pipeline

PROBLEM = ("Problem statement: SPPU Second Year (Semesters 3 and 4) results come as one composite PDF covering every "
           "department. Faculty must find their own students by hand, which is slow and error prone, and there is no "
           "early warning for students likely to carry a backlog in Semester 4. This tool extracts and validates the "
           "ledger, segregates it by department and predicts Semester 4 backlog risk from Semester 3 performance.")
SHOW = ["PRN", "Seat_No", "Name", "Department", "Sem3_SGPA", "Sem3_Backlogs", "Sem4_SGPA", "Sem4_Backlogs", "Result",
        "Risk_Status", "Risk_Probability"]
HELPER_COLS = ["Order"]          # internal sort key, left out of the CSV download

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
        scored, issues, metrics = run_pipeline(str(pdf_path), "output",
                                               lambda i, n: bar.progress(i / n, text=f"Reading page {i} of {n}"))
    except Exception as exc:
        bar.empty()
        st.error(f"Could not process this PDF: {exc}")
        st.stop()
    bar.empty()
    st.session_state["result"] = {"file": upload.name, "id": hashlib.md5(data).hexdigest()[:8],
                                  "scored": scored, "issues": issues, "metrics": metrics}

res = st.session_state.get("result")
if res is None:
    st.stop()

scored, issues, metrics = res["scored"], res["issues"], res["metrics"]
labels = [DEPT_LABEL.get(c, c) for c in sorted(scored["Dept_Code"].unique())]
choice = st.selectbox("Department", ["All Departments"] + labels)
view = scored if choice == "All Departments" else scored[scored["Department"] == choice]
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


SGPA_COLS = ["Sem3_SGPA", "Sem4_SGPA"]


def red_if_missing(col):
    # Missing SGPA (backlog in that semester) is shown as --- in bold red so it stands out
    return ["color:#c00000;font-weight:bold" if v == "---" else "" for v in col]


shown = view[SHOW].copy()
for col in SGPA_COLS:
    # Turn SGPA into text ourselves, so an empty SGPA becomes "---" and Streamlit does not show a faded "None"
    vals = pd.to_numeric(shown[col], errors="coerce")
    shown[col] = vals.map(lambda v: "---" if pd.isna(v) else f"{v:.2f}")
styled = (shown.style.apply(tint, axis=1)
          .apply(red_if_missing, subset=SGPA_COLS)
          .format({"Sem3_Backlogs": "{:.0f}", "Sem4_Backlogs": "{:.0f}", "Risk_Probability": "{:.2f}"}, na_rep="---"))
st.dataframe(styled, hide_index=True)
st.caption("SGPA shows --- when the student carries a backlog in that semester, as printed in the ledger.")

st.download_button(f"Download {choice} records (CSV)",
                   view.drop(columns=HELPER_COLS, errors="ignore").to_csv(index=False).encode("utf-8"),
                   file_name=f"{choice.lower().replace(' ', '_')}_records.csv", mime="text/csv")

if metrics:
    st.caption(f"Risk model check on {metrics['n_labelled']} students with Semester 4 results "
               f"({metrics['n_at_risk']} with a backlog), cross-validated: precision {metrics['precision']:.2f}, "
               f"recall {metrics['recall']:.2f}, F1 {metrics['f1']:.2f}, ROC-AUC {metrics['roc_auc']:.2f}.")
if view_issues.empty:
    st.success("Validation: all total, credit and SGPA checks passed for the selected records.")
else:
    with st.expander(f"Validation flags ({len(view_issues)})", expanded=True):
        st.dataframe(view_issues, hide_index=True)
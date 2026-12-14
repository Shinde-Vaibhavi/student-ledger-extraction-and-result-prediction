# Student Ledger Extraction & Result Prediction System

An end-to-end local Python pipeline and web dashboard built for **SPPU Second Year Engineering (Semesters 3 & 4)** composite result ledgers. SPPU delivers all departments mixed in a single PDF, making manual sorting slow and error-prone while leaving faculty with no early warning for struggling students. This system automates PDF extraction, validates marks mathematically, segregates records department-wise, and predicts Semester 4 backlog risk from Semester 3 performance.

> **Privacy Note:** This repository uses synthetic SPPU-style ledgers only and contains no real student data.

## Key Features
- **Coordinate-Based PDF Extraction:** Parses digital PDFs using `(x, y)` word coordinates via `pdfplumber`, avoiding slow OCR and preventing column shifts on empty cells.
- **Automated Arithmetic Validation:** Audits every row and semester summary against SPPU rules (`ISE + ESE = Total`, head-wise passing cutoffs, credit tallies, and SGPA checks) before saving.
- **Departmental Segregation:** Automatically splits mixed ledgers by branch (`CE`, `AI&DS`, `ME`.`CVL`) into clean CSV rosters and a local SQLite database (`output/ledger.db`).
- **Semester 4 Backlog Risk Prediction:** Uses five performance indicators from semester 3 (such as credits passed, exam passing margin, and borderline passes) to train a balanced **Random Forest** model, tested with 5-fold cross-validation for reliable predictions.
- **Interactive Faculty Dashboard:** Provides a Streamlit web app with one-click PDF upload, department filtering, KPI cards, color-coded At-Risk/Safe tables, validation logs, and CSV export.

## Tech Stack
- **Language:** Python 3.9+
- **PDF Processing & Generation:** `pdfplumber`, `ReportLab`, `re`
- **Data Processing & Storage:** `pandas`, `NumPy`, `SQLite`
- **Machine Learning:** `scikit-learn` (Random Forest, Stratified K-Fold), `joblib`
- **Web Dashboard:** `Streamlit`

## Prerequisites & Installation

### 1. Clone the repository
```bash
git clone https://github.com/Shinde-Vaibhavi/student-ledger-extraction-and-result-prediction.git
cd student-ledger-extraction-and-result-prediction
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv
```

**Windows (Command Prompt / PowerShell):**
```bash
venv\Scripts\activate
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install numpy pandas pdfplumber reportlab scikit-learn joblib streamlit
```
## Usage & Commands

### 1. Generate a Synthetic Composite Ledger
Creates `sample_sppu_ledger.pdf` (160 synthetic students across 4 departments):
```bash
python generate_ledger.py
```

### 2. Run the Core Pipeline
Extracts, validates, segregates (CSV + SQLite in `output/`), and trains/saves `output/risk_model.joblib`:
```bash
python pipeline.py sample_sppu_ledger.pdf
```

### 3. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```
## Dashboard Preview

![Dashboard Overview](dashboard%20-1.png)

![Risk Triage Table](dashboard-2.png)

# 💊 Medication Cascade Detection System

> An AI-powered clinical decision support tool that identifies harmful prescription patterns
> to improve patient safety and reduce unnecessary medications.

---

## 📌 Abstract

Medication cascades occur when a drug's side effects are mistakenly identified as new illnesses,
resulting in needless follow-up prescriptions. This project uses a data-driven approach —
combining patient prescription history with drug side-effect databases — to detect and flag
these dangerous patterns before they harm patients.

---

## 🎯 Objective

To develop an intelligent system that:
- Identifies harmful prescription chain patterns (medication cascades)
- Scores risk on a 0–100 scale (Low / Medium / High)
- Explains *why* each case is flagged in plain language
- Checks for dangerous drug-drug interactions
- Provides an interactive dashboard for doctors

---

## 🗂 Project Structure

```
Medication-Cascade-Detection/
├── data/
│   ├── prescriptions.csv          ← Patient prescription history
│   ├── side_effects.csv           ← Known drug side effects
│   └── drug_interactions.csv     ← Known drug-drug interactions
├── src/
│   ├── preprocess.py              ← Data loading, cleaning, SQLite init
│   ├── cascade_detector.py        ← Core cascade detection logic
│   └── model.py                  ← Random Forest ML model
├── app/
│   └── app.py                    ← Streamlit web interface
├── requirements.txt
└── README.md
```

---

## ⚙️ Methodology

### 1. Data Loading & Merging
- Load `prescriptions.csv` (patient_id, drug, date, symptom)
- Load `side_effects.csv` (drug, side_effect, severity)
- Merge on `drug` name → unified dataframe for analysis

### 2. Cascade Detection Algorithm
For each patient, sorted by prescription date:
```
For each prescription Rx_i:
    For each previous prescription Rx_j (within 30-day window):
        If Rx_i symptom MATCHES Rx_j drug's known side effects:
            → MEDICATION CASCADE DETECTED
```

### 3. Risk Scoring (0–100)
| Factor | Max Points |
|---|---|
| Side effect severity (mild/moderate/severe) | 40 |
| Time proximity (shorter gap = higher risk) | 30 |
| Polypharmacy (number of concurrent drugs) | 30 |

### 4. Machine Learning
- **Model:** Random Forest Classifier
- **Features:** days_gap, severity_score, symptom_match, prescription_index
- **Output:** Cascade probability (0.0 – 1.0)

### 5. Explainable AI (XAI)
Every detected cascade includes a plain-language explanation:
> *"Lisinopril is known to cause 'cough' as a moderate side effect.
> 9 day(s) later, 'cough' was reported and Amlodipine was prescribed.
> This pattern suggests the symptom may be a side effect rather than a new condition."*

---

## 🚀 How to Run

### Step 1: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Launch the Streamlit app
```bash
streamlit run app/app.py
```

The database (`medical.db`) is auto-created on first run from the CSV files.

---

## 📊 Features

| Feature | Description |
|---|---|
| 🏠 Home Dashboard | Population-level stats, risk charts, cascade table |
| 🔍 Patient Analysis | Per-patient cascade detection, timeline, drug interactions |
| 📊 Population Report | Aggregate analysis, downloadable CSV report |
| Risk Scoring | 0–100 score with Low / Medium / High levels |
| XAI Explanation | Plain-language reason for each cascade flag |
| Drug Interaction Check | Flags dangerous drug combinations |
| SQLite Database | Persistent storage for all patient data |

---

## 🛠 Tools & Technologies

- **Python 3.9+**
- **Pandas / NumPy** — Data processing
- **Scikit-learn** — Random Forest ML model
- **Matplotlib** — Data visualizations
- **SQLite** — Local database (via Python's built-in `sqlite3`)
- **Streamlit** — Web UI framework

---

## 📈 Expected Results

- Early detection of medication cascades
- Reduction in unnecessary prescriptions
- Risk-stratified alerts (Low / Medium / High)
- Improved clinical decision support for doctors
- Fully explainable AI outputs

---

## 🎤 Viva Explanation (copy-paste ready)

> *"This project detects medication cascades using patient prescription history and drug side-effect data.
> We combine two datasets — prescriptions and side effects — joined on drug name, then analyze
> temporal patterns to identify when a reported symptom may actually be a side effect of a previously
> prescribed drug rather than a new disease. Using machine learning and rule-based temporal analysis,
> the system calculates a 0–100 risk score, flags risky prescription sequences, and provides
> plain-language explanations to support doctors in making safer decisions. The interface is built
> with Streamlit and backed by a SQLite database."*

---

## 👤 Author

Final Year Project — Medication Cascade Detection System  
Tools: Python · Pandas · Scikit-learn · Streamlit · SQLite · Matplotlib

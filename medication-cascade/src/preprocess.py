"""
preprocess.py
Data loading, cleaning and merging for Medication Cascade Detection System
"""

import pandas as pd
import numpy as np
import sqlite3
import os


DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'medical.db')


def load_data():
    """Load all CSV datasets."""
    prescriptions = pd.read_csv(os.path.join(DATA_DIR, 'prescriptions.csv'))
    side_effects = pd.read_csv(os.path.join(DATA_DIR, 'side_effects.csv'))
    interactions = pd.read_csv(os.path.join(DATA_DIR, 'drug_interactions.csv'))
    return prescriptions, side_effects, interactions


def clean_prescriptions(df):
    """Clean and standardize prescription data."""
    df = df.copy()
    df['drug'] = df['drug'].str.strip().str.title()
    df['symptom'] = df['symptom'].str.strip().str.lower().fillna('')
    df['diagnosis'] = df['diagnosis'].str.strip().fillna('')
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(['patient_id', 'date']).reset_index(drop=True)
    return df


def clean_side_effects(df):
    """Clean and standardize side effects data."""
    df = df.copy()
    df['drug'] = df['drug'].str.strip().str.title()
    df['side_effect'] = df['side_effect'].str.strip().str.lower()
    df['severity'] = df['severity'].str.strip().str.lower()
    return df


def clean_interactions(df):
    """Clean drug interactions data."""
    df = df.copy()
    df['drug1'] = df['drug1'].str.strip().str.title()
    df['drug2'] = df['drug2'].str.strip().str.title()
    df['severity'] = df['severity'].str.strip().str.lower()
    return df


def merge_datasets(prescriptions, side_effects):
    """Merge prescriptions with side effects on drug name."""
    merged = prescriptions.merge(
        side_effects[['drug', 'side_effect', 'severity', 'category']],
        on='drug',
        how='left'
    )
    return merged


def save_to_sqlite(prescriptions, side_effects, interactions):
    """Save all dataframes to SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    prescriptions.to_sql('prescriptions', conn, if_exists='replace', index=False)
    side_effects.to_sql('side_effects', conn, if_exists='replace', index=False)
    interactions.to_sql('drug_interactions', conn, if_exists='replace', index=False)
    conn.close()
    print(f"[DB] Data saved to {DB_PATH}")


def load_from_sqlite():
    """Load data from SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    prescriptions = pd.read_sql("SELECT * FROM prescriptions", conn)
    side_effects = pd.read_sql("SELECT * FROM side_effects", conn)
    interactions = pd.read_sql("SELECT * FROM drug_interactions", conn)
    conn.close()
    prescriptions['date'] = pd.to_datetime(prescriptions['date'])
    return prescriptions, side_effects, interactions


def get_all_patients():
    """Return list of all patient IDs from the DB."""
    conn = sqlite3.connect(DB_PATH)
    patients = pd.read_sql("SELECT DISTINCT patient_id FROM prescriptions ORDER BY patient_id", conn)
    conn.close()
    return patients['patient_id'].tolist()


def db_needs_refresh():
    """Return True when CSV source files are newer than the SQLite DB or the DB is missing."""
    if not os.path.exists(DB_PATH):
        return True

    db_mtime = os.path.getmtime(DB_PATH)
    csv_files = ['prescriptions.csv', 'side_effects.csv', 'drug_interactions.csv']
    for csv_file in csv_files:
        csv_path = os.path.join(DATA_DIR, csv_file)
        if not os.path.exists(csv_path) or os.path.getmtime(csv_path) > db_mtime:
            return True
    return False


def append_to_csv(df, csv_file):
    """Append a DataFrame row to a CSV file, creating the file if needed."""
    csv_path = os.path.join(DATA_DIR, csv_file)
    header = not os.path.exists(csv_path)
    df.to_csv(csv_path, mode='a', index=False, header=header)


def ensure_db():
    """Rebuild the SQLite database from CSV if needed."""
    if db_needs_refresh():
        initialize_db()


def append_prescription(patient_id, drug, date, symptom, diagnosis):
    """Add a new prescription row to the DB and CSV."""
    ensure_db()
    new_row = pd.DataFrame([{
        'patient_id': patient_id,
        'drug': drug,
        'date': pd.to_datetime(date).strftime('%Y-%m-%d'),
        'symptom': symptom,
        'diagnosis': diagnosis,
    }])
    new_row = clean_prescriptions(new_row)

    conn = sqlite3.connect(DB_PATH)
    new_row.to_sql('prescriptions', conn, if_exists='append', index=False)
    conn.close()
    append_to_csv(new_row, 'prescriptions.csv')


def append_side_effect(drug, side_effect, severity, category):
    """Add a new side effect row to the DB and CSV."""
    ensure_db()
    new_row = pd.DataFrame([{
        'drug': drug,
        'side_effect': side_effect,
        'severity': severity,
        'category': category,
    }])
    new_row = clean_side_effects(new_row)

    conn = sqlite3.connect(DB_PATH)
    new_row.to_sql('side_effects', conn, if_exists='append', index=False)
    conn.close()
    append_to_csv(new_row, 'side_effects.csv')


def append_interaction(drug1, drug2, interaction_type, severity, description):
    """Add a new drug interaction row to the DB and CSV."""
    ensure_db()
    new_row = pd.DataFrame([{
        'drug1': drug1,
        'drug2': drug2,
        'interaction_type': interaction_type,
        'severity': severity,
        'description': description,
    }])
    new_row = clean_interactions(new_row)

    conn = sqlite3.connect(DB_PATH)
    new_row.to_sql('drug_interactions', conn, if_exists='append', index=False)
    conn.close()
    append_to_csv(new_row, 'drug_interactions.csv')


def initialize_db():
    """Full pipeline: load CSVs → clean → save to SQLite."""
    prescriptions, side_effects, interactions = load_data()
    prescriptions = clean_prescriptions(prescriptions)
    side_effects = clean_side_effects(side_effects)
    interactions = clean_interactions(interactions)
    save_to_sqlite(prescriptions, side_effects, interactions)
    return prescriptions, side_effects, interactions


if __name__ == "__main__":
    initialize_db()
    print("Database initialized successfully.")

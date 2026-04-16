"""
model.py
Machine Learning model for predicting medication cascade probability.
Uses Random Forest with feature engineering from prescription history.
"""

import pandas as pd
import numpy as np
import os
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score


MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'cascade_model.pkl')


def engineer_features(prescriptions, side_effects):
    """
    Create ML features from prescription data.
    Each row = one prescription event, labeled 1 if it's part of a cascade, 0 otherwise.
    """
    # Merge to get side effect info for the previous drug
    se_lookup = (
        side_effects.groupby('drug')['side_effect']
        .apply(list)
        .to_dict()
    )

    severity_lookup = {}
    for _, row in side_effects.iterrows():
        severity_lookup[(row['drug'], row['side_effect'])] = row['severity']

    records = []

    for patient_id in prescriptions['patient_id'].unique():
        patient_rx = prescriptions[prescriptions['patient_id'] == patient_id].sort_values('date')
        patient_rx = patient_rx.reset_index(drop=True)

        for i in range(1, len(patient_rx)):
            current = patient_rx.iloc[i]
            prev = patient_rx.iloc[i - 1]

            current_symptom = str(current['symptom']).strip().lower()
            prev_drug = str(prev['drug']).strip().title()
            prev_effects = se_lookup.get(prev_drug, [])

            days_gap = (current['date'] - prev['date']).days
            symptom_matches_side_effect = int(
                any(current_symptom and current_symptom in eff for eff in prev_effects)
            )

            severity_score = 0
            for eff in prev_effects:
                if current_symptom and current_symptom in eff:
                    sev = severity_lookup.get((prev_drug, eff), 'mild')
                    severity_score = {'mild': 1, 'moderate': 2, 'severe': 3}.get(sev, 0)

            record = {
                'days_gap': days_gap,
                'symptom_matches_side_effect': symptom_matches_side_effect,
                'severity_score': severity_score,
                'num_side_effects_prev_drug': len(prev_effects),
                'prescription_index': i,
                'has_symptom': int(bool(current_symptom)),
                'label': symptom_matches_side_effect  # Use symptom match as proxy label
            }
            records.append(record)

    return pd.DataFrame(records)


def train_model(prescriptions, side_effects):
    """Train and save the Random Forest classifier."""
    df = engineer_features(prescriptions, side_effects)

    if len(df) < 5:
        print("[Model] Not enough data to train. Using rule-based detection only.")
        return None

    feature_cols = [
        'days_gap', 'symptom_matches_side_effect', 'severity_score',
        'num_side_effects_prev_drug', 'prescription_index', 'has_symptom'
    ]
    X = df[feature_cols].fillna(0)
    y = df['label']

    # Split data
    if len(df) > 10:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    else:
        X_train, X_test, y_train, y_test = X, X, y, y

    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"[Model] Training complete. Accuracy: {accuracy:.2f}")

    # Save model
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump({'model': model, 'features': feature_cols}, f)

    return model, feature_cols


def load_model():
    """Load saved model from disk."""
    if not os.path.exists(MODEL_PATH):
        return None, None
    with open(MODEL_PATH, 'rb') as f:
        data = pickle.load(f)
    return data['model'], data['features']


def predict_cascade_probability(days_gap, symptom_matches, severity_score,
                                 num_side_effects, prescription_index, has_symptom):
    """Predict cascade probability for a single prescription event."""
    model, features = load_model()
    if model is None:
        # Fallback: rule-based probability
        base = 0.2
        if symptom_matches:
            base += 0.4
        if severity_score >= 2:
            base += 0.2
        if days_gap <= 7:
            base += 0.15
        return min(base, 0.99)

    X = pd.DataFrame([[days_gap, symptom_matches, severity_score,
                        num_side_effects, prescription_index, has_symptom]],
                     columns=features)
    prob = model.predict_proba(X)[0]
    return float(prob[1]) if len(prob) > 1 else float(prob[0])


def get_feature_importances():
    """Return feature importances from the trained model."""
    model, features = load_model()
    if model is None or features is None:
        return {}
    importances = model.feature_importances_
    return dict(zip(features, importances.round(3)))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from preprocess import load_from_sqlite, initialize_db

    try:
        prescriptions, side_effects, _ = load_from_sqlite()
    except Exception:
        prescriptions, side_effects, _ = initialize_db()

    train_model(prescriptions, side_effects)
    print("Feature importances:", get_feature_importances())

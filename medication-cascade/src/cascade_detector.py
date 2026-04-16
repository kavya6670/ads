"""
cascade_detector.py
Core logic for detecting medication cascades using temporal symptom-side-effect matching.
"""

import pandas as pd
import numpy as np


SEVERITY_WEIGHTS = {'mild': 0.3, 'moderate': 0.6, 'severe': 1.0}

CASCADE_WINDOW_DAYS = 30   # Max days between drug A and new prescription to count as cascade


def detect_cascades_for_patient(patient_id, prescriptions, side_effects, interactions):
    """
    Detect medication cascades for a single patient.

    Returns a list of detected cascade events with explanations and risk scores.
    """
    # Get patient prescriptions sorted by date
    patient_rx = prescriptions[prescriptions['patient_id'] == patient_id].copy()
    patient_rx = patient_rx.sort_values('date').reset_index(drop=True)

    if len(patient_rx) < 2:
        return []

    # Build side effects lookup: drug → list of side effects
    se_lookup = (
        side_effects.groupby('drug')
        .apply(lambda x: x[['side_effect', 'severity']].to_dict('records'))
        .to_dict()
    )

    # Build interactions lookup
    interaction_lookup = build_interaction_lookup(interactions)

    cascades = []

    for i in range(1, len(patient_rx)):
        current = patient_rx.iloc[i]
        current_symptom = str(current['symptom']).strip().lower()

        if not current_symptom:
            continue

        # Check all previous drugs within the time window
        for j in range(i - 1, -1, -1):
            prev = patient_rx.iloc[j]
            days_gap = (current['date'] - prev['date']).days

            if days_gap > CASCADE_WINDOW_DAYS:
                break  # Too old to be relevant

            prev_drug = str(prev['drug']).strip().title()
            prev_effects = se_lookup.get(prev_drug, [])

            for effect_info in prev_effects:
                side_eff = str(effect_info.get('side_effect', '')).lower()
                severity = str(effect_info.get('severity', 'mild')).lower()

                # Match: symptom that triggered new drug matches previous drug's side effect
                if current_symptom and side_eff and (
                    current_symptom == side_eff or
                    current_symptom in side_eff or
                    side_eff in current_symptom
                ):
                    risk_score = calculate_risk_score(severity, days_gap, i, patient_rx)
                    drug_interaction = check_drug_interaction(
                        prev_drug, current['drug'], interaction_lookup
                    )

                    cascade_event = {
                        'patient_id': patient_id,
                        'triggering_drug': prev_drug,
                        'triggering_drug_date': prev['date'].strftime('%Y-%m-%d'),
                        'side_effect_caused': side_eff,
                        'new_drug_prescribed': str(current['drug']),
                        'new_drug_date': current['date'].strftime('%Y-%m-%d'),
                        'symptom_reported': current_symptom,
                        'days_between': days_gap,
                        'severity': severity,
                        'risk_score': risk_score,
                        'risk_level': get_risk_level(risk_score),
                        'drug_interaction': drug_interaction,
                        'explanation': build_explanation(prev_drug, side_eff, current['drug'], current_symptom, severity, days_gap),
                        'recommendation': build_recommendation(severity, drug_interaction),
                    }
                    cascades.append(cascade_event)

    return cascades


def calculate_risk_score(severity, days_gap, prescription_index, patient_rx):
    """
    Calculate risk score (0–100) based on:
    - Severity of the triggering side effect
    - How quickly the new drug was prescribed (shorter = more suspicious)
    - Number of drugs the patient is already on (polypharmacy risk)
    """
    severity_score = SEVERITY_WEIGHTS.get(severity, 0.3) * 40  # max 40 pts

    # Temporal proximity: closer gap = higher suspicion
    if days_gap <= 3:
        time_score = 30
    elif days_gap <= 7:
        time_score = 25
    elif days_gap <= 14:
        time_score = 18
    elif days_gap <= 21:
        time_score = 10
    else:
        time_score = 5

    # Polypharmacy: more drugs = higher baseline risk
    poly_score = min(prescription_index * 3, 30)

    total = severity_score + time_score + poly_score
    return min(int(total), 100)


def get_risk_level(score):
    """Map numeric score to human-readable level."""
    if score >= 70:
        return 'HIGH'
    elif score >= 40:
        return 'MEDIUM'
    else:
        return 'LOW'


def build_explanation(prev_drug, side_effect, new_drug, symptom, severity, days_gap):
    """Generate a plain-language explanation of the cascade."""
    return (
        f"{prev_drug} is known to cause '{side_effect}' as a {severity} side effect. "
        f"{days_gap} day(s) later, '{symptom}' was reported and {new_drug} was prescribed. "
        f"This pattern suggests the symptom may be a side effect of {prev_drug} rather than a new condition, "
        f"potentially creating an unnecessary medication cascade."
    )


def build_recommendation(severity, drug_interaction):
    """Generate actionable recommendations."""
    recs = []
    if severity == 'severe':
        recs.append(f"Consider discontinuing or replacing the triggering drug immediately.")
    elif severity == 'moderate':
        recs.append(f"Review if the triggering drug can be replaced with a safer alternative.")
    else:
        recs.append(f"Monitor the patient and consider whether the new drug is necessary.")

    if drug_interaction:
        recs.append(f"Drug interaction warning: {drug_interaction['description']}")

    recs.append("Consult with the patient about symptom onset timing relative to drug initiation.")
    return " | ".join(recs)


def build_interaction_lookup(interactions):
    """Build a fast lookup dict for drug-drug interactions."""
    lookup = {}
    for _, row in interactions.iterrows():
        key1 = (row['drug1'].title(), row['drug2'].title())
        key2 = (row['drug2'].title(), row['drug1'].title())
        info = {
            'severity': row['severity'],
            'interaction_type': row['interaction_type'],
            'description': row['description'],
        }
        lookup[key1] = info
        lookup[key2] = info
    return lookup


def check_drug_interaction(drug1, drug2, interaction_lookup):
    """Check if two drugs have a known interaction."""
    return interaction_lookup.get((drug1.title(), drug2.title()), None)


def detect_all_cascades(prescriptions, side_effects, interactions):
    """Run cascade detection for all patients and return combined results."""
    all_cascades = []
    for patient_id in prescriptions['patient_id'].unique():
        cascades = detect_cascades_for_patient(patient_id, prescriptions, side_effects, interactions)
        all_cascades.extend(cascades)
    return pd.DataFrame(all_cascades) if all_cascades else pd.DataFrame()


def get_cascade_summary(cascades_df):
    """Return high-level summary statistics."""
    if cascades_df.empty:
        return {}
    return {
        'total_cascades': len(cascades_df),
        'high_risk': len(cascades_df[cascades_df['risk_level'] == 'HIGH']),
        'medium_risk': len(cascades_df[cascades_df['risk_level'] == 'MEDIUM']),
        'low_risk': len(cascades_df[cascades_df['risk_level'] == 'LOW']),
        'patients_affected': cascades_df['patient_id'].nunique(),
        'top_triggering_drugs': cascades_df['triggering_drug'].value_counts().head(5).to_dict(),
    }

"""
app.py
Streamlit UI for the Medication Cascade Detection System
Run: streamlit run app/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import sys
import os

# Path setup
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocess import (
    initialize_db,
    load_from_sqlite,
    db_needs_refresh,
    get_all_patients,
    append_prescription,
    append_side_effect,
    append_interaction,
)
from cascade_detector import (
    detect_cascades_for_patient,
    detect_all_cascades,
    get_cascade_summary,
)
from model import train_model, load_model


# ─── PAGE CONFIG ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Medication Cascade Detector",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CUSTOM CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .main-title { font-size: 2rem; font-weight: 700; color: #1a1a2e; margin-bottom: 0; }
    .sub-title  { font-size: 1rem; color: #555; margin-top: 0.2rem; }
    .risk-high   { background: #fee2e2; border-left: 5px solid #dc2626; padding: 12px 16px; border-radius: 6px; margin: 8px 0; }
    .risk-medium { background: #fef3c7; border-left: 5px solid #d97706; padding: 12px 16px; border-radius: 6px; margin: 8px 0; }
    .risk-low    { background: #d1fae5; border-left: 5px solid #059669; padding: 12px 16px; border-radius: 6px; margin: 8px 0; }
    .info-box    { background: #eff6ff; border-left: 5px solid #3b82f6; padding: 12px 16px; border-radius: 6px; margin: 8px 0; }
    .metric-card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; text-align: center; }
    .metric-number { font-size: 2rem; font-weight: 700; color: #1e293b; }
    .metric-label  { font-size: 0.85rem; color: #64748b; }
    .drug-badge { display: inline-block; background: #dbeafe; color: #1e40af;
                  padding: 3px 10px; border-radius: 20px; font-size: 0.85rem; margin: 2px; }
</style>
""", unsafe_allow_html=True)


# ─── INIT ─────────────────────────────────────────────────────────────────────

@st.cache_resource
def init_system(reload_version=0):
    """Initialize DB and train model on first load."""
    try:
        if db_needs_refresh():
            raise FileNotFoundError("CSV data is newer than database, rebuilding from CSV files.")
        prescriptions, side_effects, interactions = load_from_sqlite()
    except Exception:
        prescriptions, side_effects, interactions = initialize_db()

    try:
        model, features = load_model()
        if model is None:
            train_model(prescriptions, side_effects)
    except Exception:
        pass

    return prescriptions, side_effects, interactions


if 'reload_version' not in st.session_state:
    st.session_state.reload_version = 0


def reload_data():
    st.session_state.reload_version += 1
    st.experimental_rerun()


prescriptions, side_effects, interactions = init_system(st.session_state.reload_version)


# ─── SIDEBAR ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 💊 Navigation")
    page = st.radio(
        "Go to",
        ["🏠 Home Dashboard", "🔍 Patient Analysis", "📊 Population Report", "📝 Add Data", "ℹ️ About"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("#### Quick Stats")
    all_cascades = detect_all_cascades(prescriptions, side_effects, interactions)
    summary = get_cascade_summary(all_cascades)
    st.metric("Total Patients", prescriptions['patient_id'].nunique())
    st.metric("Cascades Detected", summary.get('total_cascades', 0))
    st.metric("High Risk Cases", summary.get('high_risk', 0))


# ─── PAGE: HOME DASHBOARD ─────────────────────────────────────────────────────

if page == "🏠 Home Dashboard":
    st.markdown('<p class="main-title">💊 Medication Cascade Detection System</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">AI-powered detection of harmful prescription patterns for safer clinical decisions</p>', unsafe_allow_html=True)
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-number">{prescriptions['patient_id'].nunique()}</div>
            <div class="metric-label">Total Patients</div></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-number">{len(prescriptions)}</div>
            <div class="metric-label">Prescriptions</div></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-number" style="color:#dc2626">{summary.get('total_cascades', 0)}</div>
            <div class="metric-label">Cascades Found</div></div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-number" style="color:#d97706">{summary.get('high_risk', 0)}</div>
            <div class="metric-label">High Risk</div></div>""", unsafe_allow_html=True)

    st.markdown("---")

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Risk Level Distribution")
        if not all_cascades.empty:
            risk_counts = all_cascades['risk_level'].value_counts()
            colors = {'HIGH': '#dc2626', 'MEDIUM': '#d97706', 'LOW': '#059669'}
            fig, ax = plt.subplots(figsize=(5, 4))
            bars = ax.bar(risk_counts.index,
                          risk_counts.values,
                          color=[colors.get(r, '#999') for r in risk_counts.index],
                          edgecolor='white', linewidth=1.5)
            ax.set_ylabel("Number of Cascades")
            ax.set_title("Cascades by Risk Level", fontweight='bold')
            for bar, val in zip(bars, risk_counts.values):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                        str(val), ha='center', va='bottom', fontweight='bold')
            ax.spines[['top', 'right']].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig)
        else:
            st.info("No cascades detected in the dataset.")

    with col_b:
        st.subheader("Top Triggering Drugs")
        if not all_cascades.empty:
            top_drugs = all_cascades['triggering_drug'].value_counts().head(6)
            fig2, ax2 = plt.subplots(figsize=(5, 4))
            ax2.barh(top_drugs.index[::-1], top_drugs.values[::-1],
                     color='#3b82f6', edgecolor='white')
            ax2.set_xlabel("Number of Cascades")
            ax2.set_title("Most Common Triggering Drugs", fontweight='bold')
            ax2.spines[['top', 'right']].set_visible(False)
            fig2.tight_layout()
            st.pyplot(fig2)

    # All cascades table
    st.subheader("All Detected Cascades")
    if not all_cascades.empty:
        display_cols = ['patient_id', 'triggering_drug', 'side_effect_caused',
                        'new_drug_prescribed', 'days_between', 'risk_level', 'risk_score']
        st.dataframe(
            all_cascades[display_cols].sort_values('risk_score', ascending=False),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No cascades detected.")


# ─── PAGE: PATIENT ANALYSIS ───────────────────────────────────────────────────

elif page == "🔍 Patient Analysis":
    st.markdown("## 🔍 Patient-Level Cascade Analysis")
    st.markdown("Select a patient to see their full prescription timeline and cascade analysis.")

    patients = get_all_patients()
    selected_patient = st.selectbox("Select Patient ID", patients)

    if selected_patient:
        patient_rx = prescriptions[prescriptions['patient_id'] == selected_patient].sort_values('date')

        col1, col2 = st.columns([1, 2])

        with col1:
            st.subheader("Prescription History")
            st.dataframe(
                patient_rx[['drug', 'date', 'symptom', 'diagnosis']],
                hide_index=True,
                use_container_width=True
            )

        with col2:
            st.subheader("Prescription Timeline")
            fig, ax = plt.subplots(figsize=(8, max(2, len(patient_rx) * 0.6)))
            dates = pd.to_datetime(patient_rx['date'])
            drugs = patient_rx['drug'].tolist()
            colors_list = plt.cm.Set2(np.linspace(0, 1, len(drugs)))

            for idx, (date, drug, color) in enumerate(zip(dates, drugs, colors_list)):
                ax.barh(idx, 1, left=date.toordinal(), color=color, height=0.5, alpha=0.85)
                ax.text(date.toordinal() + 0.5, idx, f"  {drug}", va='center', fontsize=9)

            ax.set_yticks(range(len(drugs)))
            ax.set_yticklabels([f"Rx {i+1}" for i in range(len(drugs))], fontsize=9)
            ax.set_xticks([])
            ax.set_title(f"Drug Timeline — {selected_patient}", fontweight='bold')
            ax.spines[['top', 'right', 'bottom']].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig)

        # Cascade detection
        st.subheader("⚠️ Cascade Detection Results")
        cascades = detect_cascades_for_patient(selected_patient, prescriptions, side_effects, interactions)

        if cascades:
            for c in cascades:
                risk = c['risk_level']
                css_class = {'HIGH': 'risk-high', 'MEDIUM': 'risk-medium', 'LOW': 'risk-low'}.get(risk, 'info-box')
                risk_emoji = {'HIGH': '🔴', 'MEDIUM': '🟡', 'LOW': '🟢'}.get(risk, '🔵')

                st.markdown(f"""
                <div class="{css_class}">
                    <strong>{risk_emoji} {risk} RISK — Cascade Detected</strong><br>
                    <b>Trigger:</b> {c['triggering_drug']} → side effect: <i>{c['side_effect_caused']}</i><br>
                    <b>New Drug:</b> {c['new_drug_prescribed']} (prescribed for <i>{c['symptom_reported']}</i>)<br>
                    <b>Gap:</b> {c['days_between']} day(s) &nbsp;|&nbsp; <b>Risk Score:</b> {c['risk_score']}/100
                </div>
                """, unsafe_allow_html=True)

                with st.expander(f"📋 Full Explanation & Recommendation — {c['triggering_drug']} → {c['new_drug_prescribed']}"):
                    st.markdown(f"**Explanation:** {c['explanation']}")
                    st.markdown(f"**Recommendation:** {c['recommendation']}")
                    if c.get('drug_interaction'):
                        interaction = c['drug_interaction']
                        st.error(f"⚡ Drug Interaction: {interaction['description']} (Severity: {interaction['severity']})")

                # Risk gauge
                score = c['risk_score']
                fig_g, ax_g = plt.subplots(figsize=(4, 0.5))
                ax_g.barh(0, 100, color='#e2e8f0', height=0.4)
                color = '#dc2626' if score >= 70 else '#d97706' if score >= 40 else '#059669'
                ax_g.barh(0, score, color=color, height=0.4)
                ax_g.set_xlim(0, 100)
                ax_g.set_xticks([0, 30, 70, 100])
                ax_g.set_xticklabels(['0', 'Low', 'High', '100'], fontsize=8)
                ax_g.set_yticks([])
                ax_g.set_title(f"Risk Score: {score}/100", fontsize=9, fontweight='bold')
                ax_g.spines[['top', 'right', 'left']].set_visible(False)
                fig_g.tight_layout()
                st.pyplot(fig_g)
                plt.close(fig_g)

        else:
            st.markdown('<div class="info-box">✅ No medication cascades detected for this patient.</div>', unsafe_allow_html=True)

        # Drug interactions for this patient
        st.subheader("⚡ Drug Interaction Check")
        patient_drugs = patient_rx['drug'].str.title().unique().tolist()
        found_interactions = []
        for i in range(len(patient_drugs)):
            for j in range(i + 1, len(patient_drugs)):
                d1, d2 = patient_drugs[i], patient_drugs[j]
                row = interactions[
                    ((interactions['drug1'].str.title() == d1) & (interactions['drug2'].str.title() == d2)) |
                    ((interactions['drug1'].str.title() == d2) & (interactions['drug2'].str.title() == d1))
                ]
                if not row.empty:
                    found_interactions.append(row.iloc[0])

        if found_interactions:
            for interaction in found_interactions:
                sev = interaction['severity']
                css = 'risk-high' if sev == 'severe' else 'risk-medium' if sev == 'moderate' else 'risk-low'
                st.markdown(f"""
                <div class="{css}">
                    <strong>⚡ {interaction['drug1']} + {interaction['drug2']}</strong>
                    ({sev.upper()}) — {interaction['description']}
                </div>""", unsafe_allow_html=True)
        else:
            st.markdown('<div class="info-box">✅ No known drug interactions found for this patient\'s medications.</div>', unsafe_allow_html=True)


# ─── PAGE: POPULATION REPORT ──────────────────────────────────────────────────

elif page == "📊 Population Report":
    st.markdown("## 📊 Population-Wide Analysis Report")

    if all_cascades.empty:
        st.info("No cascades detected in the population.")
    else:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Patients with Cascades", summary.get('patients_affected', 0))
        with col2:
            high = summary.get('high_risk', 0)
            total = summary.get('total_cascades', 1)
            st.metric("High Risk Rate", f"{int(high/total*100)}%")
        with col3:
            avg_score = int(all_cascades['risk_score'].mean())
            st.metric("Avg Risk Score", f"{avg_score}/100")

        st.subheader("Cascade Severity by Drug")
        pivot = all_cascades.groupby(['triggering_drug', 'risk_level']).size().unstack(fill_value=0)
        if not pivot.empty:
            fig3, ax3 = plt.subplots(figsize=(10, 4))
            colors_map = {'HIGH': '#dc2626', 'MEDIUM': '#d97706', 'LOW': '#059669'}
            bottom = np.zeros(len(pivot))
            for level in ['HIGH', 'MEDIUM', 'LOW']:
                if level in pivot.columns:
                    ax3.bar(pivot.index, pivot[level], bottom=bottom,
                            color=colors_map[level], label=level, alpha=0.9)
                    bottom += pivot[level].values
            ax3.set_xlabel("Drug")
            ax3.set_ylabel("Count")
            ax3.set_title("Cascade Count by Drug and Risk Level", fontweight='bold')
            ax3.legend()
            ax3.spines[['top', 'right']].set_visible(False)
            plt.xticks(rotation=30, ha='right')
            fig3.tight_layout()
            st.pyplot(fig3)

        st.subheader("Side Effects Most Commonly Missed")
        top_effects = all_cascades['side_effect_caused'].value_counts().head(8)
        fig4, ax4 = plt.subplots(figsize=(8, 4))
        ax4.bar(top_effects.index, top_effects.values, color='#8b5cf6', alpha=0.85)
        ax4.set_ylabel("Times Misidentified as New Condition")
        ax4.set_title("Most Commonly Missed Side Effects", fontweight='bold')
        ax4.spines[['top', 'right']].set_visible(False)
        plt.xticks(rotation=20, ha='right')
        fig4.tight_layout()
        st.pyplot(fig4)

        st.subheader("Full Cascade Report")
        st.dataframe(all_cascades.sort_values('risk_score', ascending=False), use_container_width=True, hide_index=True)

        csv_data = all_cascades.to_csv(index=False)
        st.download_button(
            label="⬇️ Download Full Report as CSV",
            data=csv_data,
            file_name="cascade_report.csv",
            mime="text/csv"
        )


# ─── PAGE: DATA ENTRY ─────────────────────────────────────────────────────────

elif page == "📝 Add Data":
    st.markdown("## 📝 Add New Data via UI")
    st.markdown("Enter new prescriptions, side effects, or drug interactions directly inside the app.")

    if 'saved_message' in st.session_state:
        st.success(st.session_state.pop('saved_message'))

    with st.expander("Add Prescription"):
        with st.form("prescription_form"):
            patient_id = st.text_input("Patient ID")
            drug = st.text_input("Drug Name")
            date = st.date_input("Prescription Date", value=pd.to_datetime('today'))
            symptom = st.text_input("Symptom / Reason for new drug")
            diagnosis = st.text_input("Diagnosis")
            submitted = st.form_submit_button("Save Prescription")

        if submitted:
            if not patient_id.strip() or not drug.strip():
                st.error("Patient ID and Drug Name are required.")
            else:
                append_prescription(
                    patient_id.strip(),
                    drug.strip(),
                    date,
                    symptom.strip(),
                    diagnosis.strip(),
                )
                st.session_state.saved_message = "Prescription added successfully."
                reload_data()

    with st.expander("Add Side Effect"):
        with st.form("side_effect_form"):
            se_drug = st.text_input("Drug Name", key="se_drug")
            side_effect = st.text_input("Side Effect")
            severity = st.selectbox("Severity", ['mild', 'moderate', 'severe'])
            category = st.text_input("Drug Category")
            submitted = st.form_submit_button("Save Side Effect")

        if submitted:
            if not se_drug.strip() or not side_effect.strip():
                st.error("Drug Name and Side Effect are required.")
            else:
                append_side_effect(
                    se_drug.strip(),
                    side_effect.strip(),
                    severity,
                    category.strip(),
                )
                st.session_state.saved_message = "Side effect added successfully."
                reload_data()

    with st.expander("Add Drug Interaction"):
        with st.form("interaction_form"):
            drug1 = st.text_input("Drug 1", key="int_drug1")
            drug2 = st.text_input("Drug 2")
            interaction_type = st.text_input("Interaction Type")
            severity = st.selectbox("Severity", ['mild', 'moderate', 'severe'], key="int_severity")
            description = st.text_area("Description")
            submitted = st.form_submit_button("Save Interaction")

        if submitted:
            if not drug1.strip() or not drug2.strip() or not interaction_type.strip():
                st.error("Drug names and interaction type are required.")
            else:
                append_interaction(
                    drug1.strip(),
                    drug2.strip(),
                    interaction_type.strip(),
                    severity,
                    description.strip(),
                )
                st.session_state.saved_message = "Drug interaction added successfully."
                reload_data()


# ─── PAGE: ABOUT ──────────────────────────────────────────────────────────────

elif page == "ℹ️ About":
    st.markdown("## ℹ️ About This System")
    st.markdown("""
    ### What is a Medication Cascade?
    A **medication cascade** occurs when a side effect of Drug A is mistaken for a new disease,
    leading a doctor to prescribe Drug B. This creates a chain of unnecessary prescriptions that:
    - Increases patient risk
    - Causes avoidable side effects
    - Adds unnecessary healthcare costs

    ### How This System Works
    1. **Loads** patient prescription history and drug side-effect data
    2. **Merges** datasets using the drug name as the common key
    3. **Detects** temporal patterns: symptom reported after drug → matches drug's known side effects
    4. **Scores** each cascade 0–100 based on severity, time gap, and polypharmacy risk
    5. **Explains** the detection in plain language for doctors
    6. **Flags** known drug interactions as an extra safety layer

    ### Risk Score Formula
    | Factor | Max Points |
    |---|---|
    | Side effect severity (mild/moderate/severe) | 40 |
    | Time gap between prescriptions | 30 |
    | Number of drugs (polypharmacy risk) | 30 |

    ### Tools & Technologies
    - **Python** — Core language
    - **Pandas / NumPy** — Data processing
    - **Scikit-learn** — Random Forest ML model
    - **SQLite** — Local database storage
    - **Matplotlib** — Visualizations
    - **Streamlit** — Web interface
    """)

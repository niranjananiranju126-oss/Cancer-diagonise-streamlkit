# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from fpdf import FPDF
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
import re

# --- Page Configuration ---
st.set_page_config(page_title="Breast Cancer ML Dashboard", layout="wide")
st.title("🩺 Breast Cancer Diagnostic & Treatment Dashboard")

# --- Data Loading & Preprocessing ---
@st.cache_data
def get_clean_data():
    try:
        # Update this path if necessary
        df = pd.read_csv("C:\\Users\\Admin\\OneDrive\\Desktop\\Dataset.csv")
        df = df.drop(columns=['id', 'Unnamed: 32'], errors='ignore')
        le = LabelEncoder()
        df['diagnosis_encoded'] = le.fit_transform(df['diagnosis'])
        return df, le
    except FileNotFoundError:
        st.error("Dataset.csv not found. Please ensure the path is correct.")
        return None, None

df, le = get_clean_data()
if df is not None:
    X = df.drop(columns=['diagnosis', 'diagnosis_encoded'])
    y = df['diagnosis_encoded']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# --- Remedial Logic Function ---
def get_remedial_info(result):
    if result == "Malignant":
        return {
            "status": "Urgent Medical Consultation Required",
            "steps": [
                "Biopsy Confirmation: Immediate histological examination to confirm cell type.",
                "Staging: CT scans, Bone scans, or PET scans to determine if the cancer has spread.",
                "Oncology Referral: Consult with Surgical, Medical, and Radiation oncologists.",
                "Treatment Options: May include Lumpectomy/Mastectomy, Chemotherapy, or Radiation.",
                "Support Systems: Engage with clinical social workers and patient support groups."
            ],
            "color": (200, 0, 0)
        }
    else:
        return {
            "status": "Routine Monitoring Recommended",
            "steps": [
                "Regular Screening: Continue annual or biennial mammograms as per age guidelines.",
                "Clinical Follow-up: Schedule a follow-up in 6 months to monitor any changes.",
                "Self-Examination: Monthly breast self-exams to detect new lumps or skin changes.",
                "Healthy Lifestyle: Maintain a balanced diet and regular exercise to reduce future risks.",
                "Consultation: If the lump grows or changes shape, return for a re-evaluation."
            ],
            "color": (0, 128, 0)
        }

# --- PDF Generation Function (Updated with Patient Details) ---
def create_pdf(patient_info, input_data, result, remedial_info):
    pdf = FPDF()
    pdf.add_page()
    
    # 1. Header
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, "ADVANCED PATHOLOGY & TREATMENT REPORT", ln=True, align='C')
    pdf.set_font("Arial", '', 10)
    pdf.cell(0, 10, f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True, align='C')
    pdf.ln(5)
    
    # 2. Patient Information Section
    pdf.set_fill_color(230, 230, 230)
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, " PATIENT DETAILS", ln=True, fill=True)
    pdf.set_font("Arial", '', 11)
    pdf.cell(0, 8, f"Name: {patient_info['name']}", ln=True)
    pdf.cell(0, 8, f"Patient ID: {patient_info['id']}", ln=True)
    pdf.cell(0, 8, f"Contact: {patient_info['mobile']}", ln=True)
    pdf.ln(5)
    
    # 3. Result Section
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, "Clinical Prediction:", ln=True)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(5)
    
    pdf.set_font("Arial", 'B', 18)
    pdf.set_text_color(*remedial_info['color'])
    pdf.cell(0, 12, f"RESULT: {result.upper()}", ln=True)
    pdf.set_text_color(0, 0, 0)
    
    # 4. Parameters Table
    pdf.ln(5)
    pdf.set_font("Arial", 'B', 11)
    pdf.cell(95, 10, " Feature (Parameter)", border=1)
    pdf.cell(45, 10, " Measured Value", border=1, ln=True)
    pdf.set_font("Arial", '', 10)
    for key, val in input_data.items():
        pdf.cell(95, 8, f" {key.replace('_', ' ').title()}", border=1)
        pdf.cell(45, 8, f" {val:.4f}", border=1, ln=True)
    
    # 5. Remedial Actions
    pdf.ln(10)
    pdf.set_font("Arial", 'B', 13)
    pdf.cell(0, 10, "Recommended Remedial Actions:", ln=True)
    pdf.set_font("Arial", 'B', 11)
    pdf.cell(0, 8, f"Status: {remedial_info['status']}", ln=True)
    pdf.set_font("Arial", '', 11)
    for step in remedial_info['steps']:
        pdf.multi_cell(0, 7, f"- {step}")
    
    # 6. Footer
    pdf.set_y(-35)
    pdf.set_font("Arial", 'I', 8)
    pdf.set_text_color(100, 100, 100)
    pdf.multi_cell(0, 4, "DISCLAIMER: This report is AI-generated and for informational purposes only. "
                         "Final clinical decisions must be made by a qualified oncologist.", align='C')
    
    return pdf.output(dest='S').encode('latin-1')

# --- Sidebar & Tabs Layout ---
if df is not None:
    # --- NEW: Patient Details Sidebar Section ---
    st.sidebar.header("👤 Patient Information")
    p_name = st.sidebar.text_input("Full Name")
    p_id = st.sidebar.text_input("Patient ID")
    p_mobile = st.sidebar.text_input("Mobile Number (10 Digits)")
    
    # Mobile Validation Logic
    is_mobile_valid = len(p_mobile) == 10 and p_mobile.isdigit()
    if p_mobile and not is_mobile_valid:
        st.sidebar.error("❌ Mobile number must be exactly 10 digits.")

    st.sidebar.divider()
    
    st.sidebar.header("🔬 Clinical Measurements")
    important_cols = ['concave points_worst', 'perimeter_worst', 'concave points_mean', 'radius_worst', 'area_worst']
    input_dict = {col: st.sidebar.number_input(f"{col}", value=float(df[col].mean())) for col in important_cols}

    tabs = st.tabs(["📊 EDA & Insights", "🧠 Model Performance", "🔮 Clinical Prediction"])

    with tabs[0]:
        st.header("Visualizing the Dataset")
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Diagnosis Distribution")
            fig1, ax1 = plt.subplots()
            sns.countplot(data=df, x='diagnosis', palette='magma', ax=ax1)
            st.pyplot(fig1)
        with col2:
            st.subheader("Radius Mean vs Texture Mean")
            fig2, ax2 = plt.subplots()
            sns.scatterplot(data=df, x='radius_mean', y='texture_mean', hue='diagnosis', alpha=0.6, ax=ax2)
            st.pyplot(fig2)

    with tabs[1]:
        st.header("ML Model Comparison")
        algo = st.selectbox("Choose Algorithm", ["Logistic Regression", "Random Forest", "SVM"])
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc = scaler.transform(X_test)

        if algo == "Logistic Regression":
            model = LogisticRegression().fit(X_train_sc, y_train)
            acc = accuracy_score(y_test, model.predict(X_test_sc))
        elif algo == "Random Forest":
            model = RandomForestClassifier(random_state=42).fit(X_train, y_train)
            acc = accuracy_score(y_test, model.predict(X_test))
        else:
            model = SVC(kernel='linear').fit(X_train_sc, y_train)
            acc = accuracy_score(y_test, model.predict(X_test_sc))
        
        st.metric("Model Accuracy", f"{acc:.2%}")

    with tabs[2]:
        st.header("Clinical Prediction Engine")
        
        # Check if patient info is filled before predicting
        can_predict = p_name and p_id and is_mobile_valid
        
        if not can_predict:
            st.warning("⚠️ Please enter all patient details (Name, ID, and 10-digit Mobile) in the sidebar to proceed.")
        
        full_input = pd.DataFrame([X.mean()], columns=X.columns)
        for col, val in input_dict.items():
            full_input[col] = val
            
        if st.button("Generate Diagnostic Result", use_container_width=True, disabled=not can_predict):
            rf_model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
            prediction = rf_model.predict(full_input)[0]
            res = "Malignant" if prediction == 1 else "Benign"
            
            st.session_state['res'] = res
            st.session_state['remedial'] = get_remedial_info(res)
            st.session_state['p_info'] = {"name": p_name, "id": p_id, "mobile": p_mobile}

        if 'res' in st.session_state:
            res = st.session_state['res']
            rem = st.session_state['remedial']
            p_info = st.session_state['p_info']
            
            st.subheader(f"Patient: {p_info['name']} (ID: {p_info['id']})")
            if res == "Malignant":
                st.error(f"### Prediction: {res}")
            else:
                st.success(f"### Prediction: {res}")

            st.subheader("📋 Recommended Remedial Treatment")
            st.info(f"**Clinical Status:** {rem['status']}")
            for step in rem['steps']:
                st.write(f"✅ {step}")

            st.divider()
            st.subheader("🖨️ Export Center")
            pdf_data = create_pdf(p_info, input_dict, res, rem)
            st.download_button(
                label="📥 Download Patient Lab Report (PDF)",
                data=pdf_data,
                file_name=f"Report_{p_info['id']}_{datetime.now().strftime('%Y%m%d')}.pdf",
                mime="application/pdf",
                use_container_width=True
            )

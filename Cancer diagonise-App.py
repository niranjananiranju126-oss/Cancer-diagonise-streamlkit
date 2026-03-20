import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io
from fpdf import FPDF
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

# --- Page Configuration ---
st.set_page_config(page_title="Breast Cancer ML Dashboard", layout="wide")
st.title("🩺 Breast Cancer Diagnostic Dashboard")

# --- Data Loading & Preprocessing ---
@st.cache_data
def get_clean_data():
    # Ensure Dataset.csv is in the same folder as this script
    df = pd.read_csv("Dataset.csv")
    df = df.drop(columns=['id', 'Unnamed: 32'], errors='ignore')
    le = LabelEncoder()
    df['diagnosis_encoded'] = le.fit_transform(df['diagnosis'])
    return df, le

df, le = get_clean_data()
X = df.drop(columns=['diagnosis', 'diagnosis_encoded'])
y = df['diagnosis_encoded']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- PDF Generation Function ---
def create_pdf(input_data, result):
    pdf = FPDF()
    pdf.add_page()
    
    # 1. Header - Centered
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, "PATHOLOGY LABORATORY REPORT", ln=True, align='C')
    pdf.set_font("Arial", '', 10)
    pdf.cell(0, 10, f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True, align='C')
    pdf.ln(10)
    
    # 2. Diagnostic Summary Section
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, "Diagnostic Summary:", ln=True)
    
    # Dynamic Line Alignment
    # Get current Y position and draw line from left margin (10) to right margin (200)
    current_y = pdf.get_y()
    pdf.line(10, current_y, 200, current_y)
    pdf.ln(8)
    
    # 3. Result Section with Color Coding
    pdf.set_font("Arial", 'B', 14)
    if result == "Malignant":
        pdf.set_text_color(200, 0, 0) # Red
    else:
        pdf.set_text_color(0, 128, 0) # Professional Green
        
    pdf.cell(0, 10, f"FINAL PREDICTION: {result.upper()}", ln=True, align='L')
    pdf.set_text_color(0, 0, 0) # Reset to black
    pdf.ln(5)
    
    # 4. Parameters Table - Better Alignment
    pdf.set_font("Arial", 'B', 11)
    pdf.set_fill_color(240, 240, 240) # Light grey header
    pdf.cell(95, 10, " Feature (Parameter)", border=1, fill=True)
    pdf.cell(45, 10, " Measured Value", border=1, ln=True, fill=True)
    
    pdf.set_font("Arial", '', 11)
    for key, val in input_data.items():
        # Clean up the key names (removing underscores) for the report
        clean_key = key.replace('_', ' ').title()
        pdf.cell(95, 10, f" {clean_key}", border=1)
        pdf.cell(45, 10, f" {val:.4f}", border=1, ln=True)
    
    # 5. Professional Footer
    pdf.set_y(-40) # Position 40mm from bottom
    pdf.set_font("Arial", 'I', 8)
    pdf.set_text_color(100, 100, 100)
    pdf.multi_cell(0, 5, "CONFIDENTIALITY NOTICE: This document contains clinical data intended for healthcare review. "
                         "DISCLAIMER: This is an AI-generated prediction based on the Breast Cancer Wisconsin dataset. "
                         "Consult a certified oncologist for definitive diagnosis.", align='C')
    
    return pdf.output(dest='S').encode('latin-1')

# --- Sidebar: Input ---
st.sidebar.header("🔬 Patient Data Input")
important_cols = ['concave points_worst', 'perimeter_worst', 'concave points_mean', 'radius_worst', 'area_worst']
input_dict = {}
for col in important_cols:
    input_dict[col] = st.sidebar.number_input(f"{col}", value=float(df[col].mean()))

# --- Tabs ---
tabs = st.tabs(["📊 EDA & Insights", "🧠 Model Performance", "🔮 Real-time Prediction"])

# --- TAB 1: EDA (FIXED) ---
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

# --- TAB 2: MODEL PERFORMANCE (FIXED) ---
with tabs[1]:
    st.header("ML Model Comparison")
    algo = st.selectbox("Choose Algorithm", ["Logistic Regression", "Random Forest", "SVM"])
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if algo == "Logistic Regression":
        model = LogisticRegression()
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    elif algo == "Random Forest":
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    else:
        model = SVC(kernel='linear', probability=True)
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

    st.metric("Accuracy Score", f"{accuracy_score(y_test, y_pred):.4f}")
    
    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    fig_cm, ax_cm = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm)
    st.pyplot(fig_cm)

# --- TAB 3: REAL-TIME PREDICTION ---
with tabs[2]:
    st.header("Clinical Prediction Engine")
    
    full_input = pd.DataFrame([X.mean()], columns=X.columns)
    for col, val in input_dict.items():
        full_input[col] = val
        
    if st.button("Generate Diagnostic Result", key="prof_predict"):
        predictor_model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
        prediction = predictor_model.predict(full_input)
        result = "Malignant" if prediction[0] == 1 else "Benign"
        st.session_state['res'] = result
        st.session_state['data'] = full_input

    if 'res' in st.session_state:
        res = st.session_state['res']
        if res == "Malignant":
            st.error(f"### Result: {res}")
        else:
            st.success(f"### Result: {res}")

        st.divider()
        st.subheader("Download Center")
        c1, c2 = st.columns(2)
        with c1:
            report_df = st.session_state['data'][important_cols].copy()
            report_df['Result'] = res
            csv_data = report_df.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Download Data (CSV)", csv_data, "patient_data.csv", "text/csv", key="csv_btn")
        with c2:
            pdf_data = create_pdf(input_dict, res)
            st.download_button("📄 Download Lab Report (PDF)", pdf_data, "Lab_Report.pdf", "application/pdf", key="pdf_btn")

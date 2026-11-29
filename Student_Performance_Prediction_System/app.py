"""
app.py
------
Student Performance Prediction System using Machine Learning
Final-Year Engineering Project Dashboard

Interactive Streamlit Application featuring:
- Dashboard Overview with Academic KPIs
- Exploratory Data Analysis & Visualizations
- Machine Learning Model Comparison & Evaluation
- Individual Student Performance Prediction
- At-Risk Student Identification & CSV Export
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# Set Matplotlib aesthetic style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
sns.set_theme(style="whitegrid", palette="muted")

from preprocessing import (
    load_data,
    clean_data,
    split_and_scale_data,
    transform_single_input,
    FEATURE_COLUMNS,
    LABEL_MAPPING,
    REVERSE_LABEL_MAPPING
)
from train_model import train_and_evaluate_all

# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Modern Dashboard Styling
st.markdown("""
<style>
    /* Main container background and typography */
    .main {
        background-color: #F8FAFC;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Title and Subtitle */
    .app-header {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 50%, #3B82F6 100%);
        padding: 24px 32px;
        border-radius: 14px;
        color: white;
        margin-bottom: 24px;
        box-shadow: 0 4px 15px rgba(37, 99, 235, 0.15);
    }
    .app-header h1 {
        color: #FFFFFF;
        font-size: 2.1rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .app-header p {
        color: #E0E7FF;
        font-size: 1.05rem;
        margin-top: 6px;
        margin-bottom: 0;
    }

    /* Metric Cards */
    .metric-card {
        background-color: #FFFFFF;
        padding: 20px 22px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        margin-bottom: 12px;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 14px rgba(0, 0, 0, 0.07);
    }
    .metric-title {
        font-size: 0.88rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-value {
        font-size: 1.85rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 6px;
    }
    .metric-subtitle {
        font-size: 0.82rem;
        color: #94A3B8;
        margin-top: 4px;
    }

    /* Status Badges */
    .badge-pass {
        background-color: #DEF7EC;
        color: #03543F;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.9rem;
        display: inline-block;
    }
    .badge-fail {
        background-color: #FDE8E8;
        color: #9B1C1C;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.9rem;
        display: inline-block;
    }

    /* Result Prediction Boxes */
    .result-box-pass {
        background: #F0FDF4;
        border: 1.5px solid #86EFAC;
        border-left: 6px solid #22C55E;
        padding: 22px;
        border-radius: 10px;
        margin: 18px 0;
    }
    .result-box-fail {
        background: #FEF2F2;
        border: 1.5px solid #FECACA;
        border-left: 6px solid #EF4444;
        padding: 22px;
        border-radius: 10px;
        margin: 18px 0;
    }

    /* Section Headers */
    .section-title {
        color: #1E293B;
        font-weight: 700;
        font-size: 1.35rem;
        margin-top: 10px;
        margin-bottom: 14px;
        border-bottom: 2px solid #E2E8F0;
        padding-bottom: 6px;
    }

    /* Sidebar Customization */
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
    }
    section[data-testid="stSidebar"] * {
        color: #F1F5F9 !important;
    }
    section[data-testid="stSidebar"] .stRadio label {
        font-size: 0.95rem;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Path Configurations & Helpers
# ---------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
METRICS_PATH = os.path.join(MODELS_DIR, "model_metrics.json")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
ALL_MODELS_PATH = os.path.join(MODELS_DIR, "all_models.pkl")

@st.cache_data
def get_dataset():
    """Loads and caches the student dataset."""
    if not os.path.exists(DATASET_PATH):
        # Auto-generate if missing
        from generate_data import generate_student_dataset
        df_gen = generate_student_dataset(1000)
        df_gen.to_csv(DATASET_PATH, index=False)
    return load_data(DATASET_PATH)

@st.cache_resource
def load_trained_pipeline():
    """Loads and caches model artifacts."""
    if not (os.path.exists(BEST_MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(METRICS_PATH)):
        train_and_evaluate_all(DATASET_PATH, MODELS_DIR)
        
    best_model = joblib.load(BEST_MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    all_models = joblib.load(ALL_MODELS_PATH) if os.path.exists(ALL_MODELS_PATH) else {
        "Best Model": best_model
    }
    with open(METRICS_PATH, "r") as f:
        metrics_info = json.load(f)
        
    return best_model, scaler, all_models, metrics_info

# Initialize Data & Models
try:
    df = get_dataset()
    best_model, scaler, all_models, metrics_info = load_trained_pipeline()
except Exception as e:
    st.error(f"Error initializing system pipeline: {str(e)}")
    st.stop()

# ---------------------------------------------------------
# Sidebar Navigation & System Controls
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### 🎓 Academic AI Portal")
    st.markdown("<p style='font-size:0.85rem; color:#94A3B8;'>Student Performance Prediction & Early Risk Detection System</p>", unsafe_allow_html=True)
    st.markdown("---")

    page = st.radio(
        "Navigation",
        [
            "📊 Dashboard",
            "📈 Data Analysis",
            "🤖 Model Comparison",
            "🎯 Student Prediction",
            "⚠️ At-Risk Students"
        ],
        index=0
    )

    st.markdown("---")
    st.markdown("#### ⚙️ Pipeline Controls")
    
    # Model Selector for Prediction Engine
    model_choices = list(all_models.keys())
    default_idx = model_choices.index(metrics_info.get("best_model_name", model_choices[0])) if metrics_info.get("best_model_name") in model_choices else 0
    selected_model_name = st.selectbox("Active Inference Model", model_choices, index=default_idx)
    active_model = all_models[selected_model_name]

    # Retrain Pipeline Button
    if st.button("🔄 Retrain All Models"):
        with st.spinner("Training all 4 models and recalibrating scaler..."):
            train_results = train_and_evaluate_all(DATASET_PATH, MODELS_DIR)
            st.cache_data.clear()
            st.cache_resource.clear()
            st.success(f"Models retrained! Best model: {train_results['best_model_name']}")
            st.rerun()

    # Dataset Download in Sidebar
    csv_bytes = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Dataset (CSV)",
        data=csv_bytes,
        file_name="student_performance_dataset.csv",
        mime="text/csv"
    )

    st.markdown("---")
    st.markdown("<div style='font-size:0.78rem; color:#64748B; text-align:center;'>Final Year Engineering Project<br>Machine Learning & Data Science</div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# Page 1: Dashboard Overview
# ---------------------------------------------------------
if page == "📊 Dashboard":
    st.markdown("""
    <div class="app-header">
        <h1>🎓 Student Performance Prediction System</h1>
        <p>Real-time Academic Analytics, Early Warning Monitoring, and Machine Learning Evaluation</p>
    </div>
    """, unsafe_allow_html=True)

    # Calculate Academic KPIs
    total_students = len(df)
    pass_count = int((df["Final_Result"] == "Pass").sum())
    fail_count = int((df["Final_Result"] == "Fail").sum())
    pass_pct = (pass_count / total_students) * 100
    fail_pct = (fail_count / total_students) * 100
    avg_attendance = df["Attendance"].mean()
    avg_study_hrs = df["Study_Hours"].mean()
    avg_internal = df["Internal_Marks"].mean()
    avg_prev_marks = df["Previous_Marks"].mean()

    # Display KPI Cards
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Total Enrolled</div>
            <div class="metric-value">{total_students:,}</div>
            <div class="metric-subtitle">Active Student Records</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Pass Rate</div>
            <div class="metric-value" style="color:#16A34A;">{pass_pct:.1f}%</div>
            <div class="metric-subtitle">{pass_count} Passed Students</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Fail Rate (At-Risk)</div>
            <div class="metric-value" style="color:#DC2626;">{fail_pct:.1f}%</div>
            <div class="metric-subtitle">{fail_count} Potential Risk Cases</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Avg Attendance</div>
            <div class="metric-value">{avg_attendance:.1f}%</div>
            <div class="metric-subtitle">Cohort Average</div>
        </div>
        """, unsafe_allow_html=True)

    with col5:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Avg Internal Marks</div>
            <div class="metric-value">{avg_internal:.1f}/100</div>
            <div class="metric-subtitle">Class Assessment</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='section-title'>📊 Performance Distribution & Trends</div>", unsafe_allow_html=True)
    
    chart_col1, chart_col2 = st.columns([1, 1])

    with chart_col1:
        st.markdown("##### Overall Outcome Ratio")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        colors = ["#22C55E", "#EF4444"]
        wedge_props = {"edgecolor": "white", "linewidth": 2.5, "width": 0.45}
        
        wedges, texts, autotexts = ax.pie(
            [pass_count, fail_count],
            labels=["Pass", "Fail"],
            autopct="%1.1f%%",
            startangle=140,
            colors=colors,
            wedgeprops=wedge_props,
            pctdistance=0.75
        )
        for t in texts:
            t.set_fontsize(11)
            t.set_fontweight("bold")
        for at in autotexts:
            at.set_fontsize(11)
            at.set_color("white")
            at.set_fontweight("bold")
        ax.set_title("Student Pass vs Fail Distribution", fontsize=12, fontweight="bold", pad=12)
        st.pyplot(fig)
        plt.close(fig)

    with chart_col2:
        st.markdown("##### Study Hours vs Internal Marks by Result")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.scatterplot(
            data=df,
            x="Study_Hours",
            y="Internal_Marks",
            hue="Final_Result",
            palette={"Pass": "#22C55E", "Fail": "#EF4444"},
            alpha=0.75,
            s=45,
            ax=ax
        )
        ax.set_title("Academic Performance Trendline", fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("Daily Study Hours", fontsize=10)
        ax.set_ylabel("Internal Assessment Marks", fontsize=10)
        ax.legend(title="Outcome", loc="upper left")
        st.pyplot(fig)
        plt.close(fig)

    # Summary Callout
    st.info(f"💡 **AI Engine Status:** Active model is **{selected_model_name}**. The model selected for optimal generalisation is **{metrics_info.get('best_model_name')}** with **{metrics_info.get('best_accuracy', 0)*100:.1f}% accuracy** on hold-out test data.")

# ---------------------------------------------------------
# Page 2: Exploratory Data Analysis
# ---------------------------------------------------------
elif page == "📈 Data Analysis":
    st.markdown("<div class='section-title'>📈 Exploratory Academic Data Analysis</div>", unsafe_allow_html=True)
    st.write("Understand feature distributions, correlations, and relationships influencing student success.")

    # Data Preview & Filters
    with st.expander("🔍 View Raw Academic Dataset", expanded=True):
        st.dataframe(df.head(15), use_container_width=True)
        st.caption(f"Showing first 15 of {len(df)} student records. All features cleaned and validated.")

    eda_tab1, eda_tab2, eda_tab3 = st.tabs(["📊 Correlation & Distributions", "📈 Bivariate Trends", "📋 Feature Statistics"])

    with eda_tab1:
        col_c1, col_c2 = st.columns([1.1, 0.9])
        
        with col_c1:
            st.markdown("##### Pearson Correlation Heatmap")
            # Calculate correlation on numeric columns including encoded target
            df_numeric = df[FEATURE_COLUMNS].copy()
            df_numeric["Final_Result_Encoded"] = df["Final_Result"].map(LABEL_MAPPING)

            fig, ax = plt.subplots(figsize=(6.5, 5))
            corr = df_numeric.corr()
            sns.heatmap(
                corr,
                annot=True,
                fmt=".2f",
                cmap="Blues",
                square=True,
                cbar_kws={"shrink": 0.8},
                ax=ax,
                linewidths=0.5
            )
            ax.set_title("Feature Correlation Matrix", fontsize=12, fontweight="bold", pad=10)
            st.pyplot(fig)
            plt.close(fig)

        with col_c2:
            st.markdown("##### Score Distribution by Outcome")
            fig, ax = plt.subplots(figsize=(5.5, 5))
            sns.boxplot(
                data=df,
                x="Final_Result",
                y="Previous_Marks",
                palette={"Pass": "#86EFAC", "Fail": "#FCA5A5"},
                ax=ax
            )
            ax.set_title("Previous Marks vs Final Result", fontsize=12, fontweight="bold", pad=10)
            ax.set_xlabel("Final Result", fontsize=10)
            ax.set_ylabel("Previous Semester Marks", fontsize=10)
            st.pyplot(fig)
            plt.close(fig)

    with eda_tab2:
        row2_col1, row2_col2 = st.columns(2)
        
        with row2_col1:
            st.markdown("##### Attendance vs Internal Marks")
            fig, ax = plt.subplots(figsize=(6, 4.5))
            sns.scatterplot(
                data=df,
                x="Attendance",
                y="Internal_Marks",
                hue="Final_Result",
                palette={"Pass": "#16A34A", "Fail": "#DC2626"},
                alpha=0.7,
                s=40,
                ax=ax
            )
            ax.axvline(60, color="#EF4444", linestyle="--", linewidth=1.2, label="60% Attendance Cutoff")
            ax.axhline(40, color="#F59E0B", linestyle="--", linewidth=1.2, label="40 Marks Pass Benchmark")
            ax.set_title("Attendance vs Internal Marks", fontsize=12, fontweight="bold")
            ax.legend(loc="lower right")
            st.pyplot(fig)
            plt.close(fig)

        with row2_col2:
            st.markdown("##### Study Hours Distribution (KDE)")
            fig, ax = plt.subplots(figsize=(6, 4.5))
            sns.histplot(
                data=df,
                x="Study_Hours",
                hue="Final_Result",
                kde=True,
                element="step",
                palette={"Pass": "#10B981", "Fail": "#EF4444"},
                ax=ax
            )
            ax.set_title("Study Hours Distribution (Pass vs Fail)", fontsize=12, fontweight="bold")
            ax.set_xlabel("Daily Study Hours", fontsize=10)
            st.pyplot(fig)
            plt.close(fig)

    with eda_tab3:
        st.markdown("##### Feature Descriptive Statistics")
        desc_df = df[FEATURE_COLUMNS].describe().T[["mean", "std", "min", "50%", "max"]]
        desc_df.columns = ["Mean", "Std Dev", "Min", "Median (50%)", "Max"]
        st.dataframe(desc_df.style.format("{:.2f}"), use_container_width=True)

# ---------------------------------------------------------
# Page 3: Model Comparison & Evaluation
# ---------------------------------------------------------
elif page == "🤖 Model Comparison":
    st.markdown("<div class='section-title'>🤖 Machine Learning Model Comparison & Metrics</div>", unsafe_allow_html=True)
    st.write("Four distinct classification algorithms evaluated rigorously on 20% hold-out test data (Stratified split without leakage).")

    metrics_dict = metrics_info.get("metrics", {})
    best_name = metrics_info.get("best_model_name", "Logistic Regression")

    # Display Top Metrics Cards for Each Model
    m_cols = st.columns(4)
    for idx, (m_name, m_data) in enumerate(metrics_dict.items()):
        with m_cols[idx]:
            is_best = (m_name == best_name)
            border_style = "border: 2px solid #3B82F6;" if is_best else ""
            badge = "<span style='background:#DBEAFE; color:#1D4ED8; font-size:0.75rem; padding:2px 8px; border-radius:12px; font-weight:700;'>BEST MODEL</span>" if is_best else ""
            st.markdown(f"""
            <div class="metric-card" style="{border_style}">
                <div class="metric-title">{m_name} {badge}</div>
                <div class="metric-value">{m_data['accuracy_percent']:.2f}%</div>
                <div class="metric-subtitle">F1-Score: {m_data['f1_score']:.4f}</div>
            </div>
            """, unsafe_allow_html=True)

    # Comparison Bar Chart
    st.markdown("##### Comprehensive Performance Comparison")
    
    # Prepare comparison dataframe
    comp_rows = []
    for m_name, m_data in metrics_dict.items():
        comp_rows.append({
            "Algorithm": m_name,
            "Accuracy": m_data["accuracy"],
            "Precision": m_data["precision"],
            "Recall": m_data["recall"],
            "F1-Score": m_data["f1_score"]
        })
    comp_df = pd.DataFrame(comp_rows)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    melted_df = comp_df.melt(id_vars="Algorithm", var_name="Metric", value_name="Score")
    sns.barplot(data=melted_df, x="Algorithm", y="Score", hue="Metric", palette="Blues_r", ax=ax)
    ax.set_ylim(0.70, 1.0)
    ax.set_title("Algorithm Metrics Benchmark (Hold-out Test Set)", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Metric Score (0 to 1.0)", fontsize=10)
    ax.legend(title="Metric", loc="lower right", frameon=True)
    st.pyplot(fig)
    plt.close(fig)

    # Detailed Metrics Table
    st.markdown("##### Detailed Evaluation Metrics Table")
    formatted_comp_df = comp_df.copy()
    formatted_comp_df["Accuracy"] = (formatted_comp_df["Accuracy"] * 100).map("{:.2f}%".format)
    formatted_comp_df["Precision"] = formatted_comp_df["Precision"].map("{:.4f}".format)
    formatted_comp_df["Recall"] = formatted_comp_df["Recall"].map("{:.4f}".format)
    formatted_comp_df["F1-Score"] = formatted_comp_df["F1-Score"].map("{:.4f}".format)
    st.dataframe(formatted_comp_df, use_container_width=True)

    # Confusion Matrix for Selected Model
    st.markdown(f"##### Confusion Matrix for {selected_model_name}")
    selected_metrics = metrics_dict.get(selected_model_name, {})
    cm = selected_metrics.get("confusion_matrix", [[0, 0], [0, 0]])

    col_cm1, col_cm2 = st.columns([1, 1.2])
    with col_cm1:
        fig, ax = plt.subplots(figsize=(4.5, 3.8))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Predicted Fail", "Predicted Pass"],
            yticklabels=["Actual Fail", "Actual Pass"],
            cbar=False,
            ax=ax,
            annot_kws={"size": 13, "weight": "bold"}
        )
        ax.set_title(f"Confusion Matrix: {selected_model_name}", fontsize=11, fontweight="bold")
        st.pyplot(fig)
        plt.close(fig)

    with col_cm2:
        tn, fp = cm[0][0], cm[0][1]
        fn, tp = cm[1][0], cm[1][1]
        st.markdown(f"""
        **Matrix Interpretation Breakdown:**
        - **True Negatives (TN):** **{tn}** students correctly identified as **Fail** (At-Risk).
        - **False Positives (FP):** **{fp}** students predicted to Pass but actually Failed.
        - **False Negatives (FN):** **{fn}** students predicted to Fail but actually Passed.
        - **True Positives (TP):** **{tp}** students correctly predicted to **Pass**.

        > **Significance for Teachers:** High recall on identifying Fail cases ensures students who need remedial mentoring are not overlooked.
        """)

# ---------------------------------------------------------
# Page 4: Student Performance Prediction Form
# ---------------------------------------------------------
elif page == "🎯 Student Prediction":
    st.markdown("<div class='section-title'>🎯 Student Performance Prediction Form</div>", unsafe_allow_html=True)
    st.write("Input academic details below to evaluate the likelihood of student success using machine learning.")

    with st.form("prediction_form"):
        st.markdown(f"**Model selected for inference:** `{selected_model_name}`")
        
        col1, col2 = st.columns(2)
        with col1:
            study_hours = st.slider(
                "Study Hours per Day",
                min_value=1.0,
                max_value=10.0,
                value=4.5,
                step=0.5,
                help="Average self-study and revision hours dedicated daily"
            )
            attendance = st.slider(
                "Class Attendance Percentage (%)",
                min_value=40.0,
                max_value=100.0,
                value=78.0,
                step=1.0,
                help="Cumulative attendance percentage across all subjects"
            )
            previous_marks = st.number_input(
                "Previous Semester Exam Marks (0 - 100)",
                min_value=0.0,
                max_value=100.0,
                value=68.0,
                step=1.0,
                help="Aggregate score from previous semester/examinations"
            )

        with col2:
            assignments = st.number_input(
                "Assignment Marks (0 - 100)",
                min_value=0.0,
                max_value=100.0,
                value=75.0,
                step=1.0,
                help="Average score obtained in coursework and assignments"
            )
            internal_marks = st.number_input(
                "Internal Assessment Marks (0 - 100)",
                min_value=0.0,
                max_value=100.0,
                value=70.0,
                step=1.0,
                help="Internal test marks / mid-term evaluation"
            )

        submit_btn = st.form_submit_button("🚀 Predict Performance", use_container_width=True)

    if submit_btn:
        input_data = {
            "Study_Hours": study_hours,
            "Attendance": attendance,
            "Previous_Marks": previous_marks,
            "Assignments": assignments,
            "Internal_Marks": internal_marks
        }

        # Transform using saved scaler
        scaled_input = transform_single_input(input_data, scaler)
        
        # Predict Class and Probability
        raw_pred = active_model.predict(scaled_input)[0]
        prediction_label = REVERSE_LABEL_MAPPING.get(raw_pred, "Unknown")

        # Probability calculation
        has_proba = hasattr(active_model, "predict_proba")
        if has_proba:
            probabilities = active_model.predict_proba(scaled_input)[0]
            fail_prob = probabilities[0] * 100.0
            pass_prob = probabilities[1] * 100.0
        else:
            fail_prob = 0.0 if prediction_label == "Pass" else 100.0
            pass_prob = 100.0 if prediction_label == "Pass" else 0.0

        st.markdown("---")
        st.markdown("### 📋 Prediction Diagnostic Result")

        if prediction_label == "Pass":
            st.markdown(f"""
            <div class="result-box-pass">
                <h3 style="color:#15803D; margin-top:0;">✅ Predicted Outcome: PASS</h3>
                <p style="color:#166534; font-size:1.05rem;">
                    The model predicts that this student has a <strong>strong probability of passing</strong> the final evaluation.
                </p>
                <div style="margin-top:10px;">
                    <strong>Confidence / Pass Probability:</strong> {pass_prob:.1f}% &nbsp;|&nbsp; 
                    <strong>Risk Probability:</strong> {fail_prob:.1f}%
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.progress(pass_prob / 100.0)
            st.success("🌟 **Academic Feedback:** The student demonstrates consistent attendance and satisfactory internal benchmarks. Encourage them to maintain their study routine and regular assignment submissions.")
        else:
            st.markdown(f"""
            <div class="result-box-fail">
                <h3 style="color:#B91C1C; margin-top:0;">⚠️ Predicted Outcome: FAIL (Academic Risk Detected)</h3>
                <p style="color:#991B1B; font-size:1.05rem;">
                    The model indicates that this student is <strong>at-risk academically</strong> and requires prompt intervention.
                </p>
                <div style="margin-top:10px;">
                    <strong>Failure Risk:</strong> {fail_prob:.1f}% &nbsp;|&nbsp; 
                    <strong>Pass Probability:</strong> {pass_prob:.1f}%
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.progress(fail_prob / 100.0)
            
            # Actionable Preventive Interventions
            st.warning("""
            🚨 **Recommended Preventive Actions:**
            1. **Remedial Tutoring:** Schedule targeted revision sessions for subjects with low internal marks.
            2. **Attendance Counseling:** Notify guardians if attendance is falling below 60%.
            3. **Peer Study Groups:** Pair the student with high-performing peers to boost assignment engagement.
            4. **Regular Monitoring:** Track weekly progress to catch borderline improvements.
            """)

        # Disclaimer
        st.caption("ℹ️ **Educational Disclaimer:** Machine learning predictions are diagnostic indicators derived from empirical statistical patterns. They are designed to assist faculty in proactive support and do not guarantee final examination outcomes.")

# ---------------------------------------------------------
# Page 5: At-Risk Students
# ---------------------------------------------------------
elif page == "⚠️ At-Risk Students":
    st.markdown("<div class='section-title'>⚠️ Proactive At-Risk Student Monitoring</div>", unsafe_allow_html=True)
    st.write("Automatically flag enrolled students identified by the Machine Learning model as vulnerable to academic failure.")

    # Run bulk inference across dataset
    features_scaled = pd.DataFrame(scaler.transform(df[FEATURE_COLUMNS]), columns=FEATURE_COLUMNS)
    all_predictions = active_model.predict(features_scaled)
    
    # Calculate probabilities if supported
    if hasattr(active_model, "predict_proba"):
        all_proba = active_model.predict_proba(features_scaled)
        fail_probabilities = (all_proba[:, 0] * 100).round(1)
    else:
        fail_probabilities = np.where(all_predictions == 0, 100.0, 0.0)

    # Build Analysis DataFrame
    analysis_df = df.copy()
    analysis_df["Predicted_Result"] = [REVERSE_LABEL_MAPPING[p] for p in all_predictions]
    analysis_df["Risk_Score (%)"] = fail_probabilities

    # Filter At-Risk
    at_risk_df = analysis_df[analysis_df["Predicted_Result"] == "Fail"].copy()
    at_risk_df = at_risk_df.sort_values(by="Risk_Score (%)", ascending=False)

    # Statistics
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Identified At-Risk Students</div>
            <div class="metric-value" style="color:#DC2626;">{len(at_risk_df)}</div>
            <div class="metric-subtitle">Requiring Immediate Intervention</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        critical_attendance = int((at_risk_df["Attendance"] < 60.0).sum())
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Severe Attendance Shortage (<60%)</div>
            <div class="metric-value" style="color:#EA580C;">{critical_attendance}</div>
            <div class="metric-subtitle">Eligible for Attendance Warnings</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        avg_risk_score = at_risk_df["Risk_Score (%)"].mean() if len(at_risk_df) > 0 else 0
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Mean Risk Severity</div>
            <div class="metric-value">{avg_risk_score:.1f}%</div>
            <div class="metric-subtitle">Average Failure Likelihood</div>
        </div>
        """, unsafe_allow_html=True)

    # Filter Controls
    st.markdown("##### Filter At-Risk Cohort")
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        min_risk = st.slider("Minimum Risk Severity (%)", 50, 100, 60, 5)
    with f_col2:
        max_attendance = st.slider("Maximum Attendance Filter (%)", 40, 100, 100, 5)

    filtered_at_risk = at_risk_df[
        (at_risk_df["Risk_Score (%)"] >= min_risk) &
        (at_risk_df["Attendance"] <= max_attendance)
    ]

    st.markdown(f"**Showing {len(filtered_at_risk)} students matching risk filters:**")
    
    # Color-coded table display
    st.dataframe(
        filtered_at_risk[[
            "Student_ID", "Risk_Score (%)", "Study_Hours", "Attendance",
            "Previous_Marks", "Assignments", "Internal_Marks"
        ]].reset_index(drop=True),
        use_container_width=True
    )

    # Download At-Risk CSV Button
    at_risk_csv = filtered_at_risk.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download At-Risk Student Action List (CSV)",
        data=at_risk_csv,
        file_name="at_risk_students_action_list.csv",
        mime="text/csv",
        help="Download student IDs and academic details for counselor follow-up"
    )

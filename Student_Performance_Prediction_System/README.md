# Student Performance Prediction System using Machine Learning

A complete, production-ready, and beginner-friendly web application designed for a final-year engineering project in Computer Science / Data Science / Artificial Intelligence.

---

## 📌 Project Overview
Academic institutions face the recurring challenge of identifying students who may be at risk of academic failure before semester examinations occur. 

The **Student Performance Prediction System** utilizes supervised machine learning algorithms to analyze academic, behavioral, and internal assessment factors (such as attendance, daily study hours, assignment performance, and internal marks). It predicts whether a student is likely to **Pass** or **Fail**, quantifies prediction confidence, and flags at-risk students so that teachers and mentors can take targeted preventive measures (remedial classes, counseling, attendance alerts).

---

## 🛠️ Technology Stack
- **Programming Language:** Python 3.10+
- **Data Manipulation & Analysis:** Pandas, NumPy
- **Machine Learning & Preprocessing:** Scikit-Learn
- **Model Persistence:** Joblib
- **Data Visualizations:** Matplotlib, Seaborn
- **Frontend & Interactive Dashboard:** Streamlit
- **Storage:** CSV Format (`dataset.csv`)

---

## 📁 Project Structure

```text
Student_Performance_Prediction_System/
│
├── dataset.csv            # 1,000 realistic student academic records
├── generate_data.py       # Script generating calibrated synthetic dataset
├── preprocessing.py       # Data validation, cleaning, scaling & train-test split
├── train_model.py         # Trains 4 ML models, compares metrics & saves best model
├── app.py                 # Multi-page interactive Streamlit web dashboard
├── requirements.txt       # Project dependencies
├── README.md              # Documentation and viva presentation guide
│
└── models/                # Saved serialized models & metadata
    ├── best_model.pkl     # Top-performing trained model
    ├── all_models.pkl     # Dictionary of all 4 trained candidate models
    ├── scaler.pkl         # Fitted StandardScaler (preventing data leakage)
    └── model_metrics.json # Evaluation metrics, accuracies, and confusion matrices
```

---

## 📊 Dataset Description

The dataset comprises **1,000 student academic records** with realistic engineering distributions:

| Feature Name | Type | Range / Format | Description |
|---|---|---|---|
| `Student_ID` | String | `STU_1001` - `STU_2000` | Unique student identifier |
| `Study_Hours` | Numerical | 1.0 - 10.0 hrs/day | Average daily self-study hours |
| `Attendance` | Numerical | 45.0% - 100.0% | Overall class attendance percentage |
| `Previous_Marks` | Numerical | 30.0 - 98.0 | Aggregate score in previous semester/year |
| `Assignments` | Numerical | 35.0 - 100.0 | Marks obtained in continuous assignments |
| `Internal_Marks` | Numerical | 30.0 - 100.0 | Internal test / mid-term evaluation marks |
| `Final_Result` | Categorical | `Pass` / `Fail` | Target label (Pass: ~70.1%, Fail: ~29.9%) |

> **Note on Data Realism:** The dataset is synthetic but strictly calibrated to reflect real-world engineering classroom dynamics—incorporating academic thresholds (attendance ≥ 60%, internal marks ≥ 40%) alongside realistic exam-day variance.

---

## ⚙️ Data Preprocessing & Leakage Prevention

1. **Cleaning & Missing Values:** Identifies any null entries and imputes with median values; removes duplicate student records based on `Student_ID`.
2. **Target Encoding:** Binary label mapping (`Fail` ➔ `0`, `Pass` ➔ `1`).
3. **Train-Test Split:** Stratified 80% training (800 rows) and 20% hold-out testing (200 rows) to maintain consistent class proportions.
4. **Data Leakage Safeguard:** `StandardScaler` is **fitted strictly on the training set (`X_train`)** only. Both the test set and real-time inference inputs are transformed using the pre-fitted scaler.

---

## 🤖 Machine Learning Algorithms & Results

Four core supervised classification algorithms are trained and evaluated on the 20% hold-out test set:

| Algorithm | Test Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| **Logistic Regression** | **90.00%** | **0.9225** | **0.9357** | **0.9291** |
| **Support Vector Machine (SVM)** | **88.50%** | **0.9034** | **0.9357** | **0.9193** |
| **Naive Bayes (GaussianNB)** | **87.50%** | **0.9078** | **0.9143** | **0.9110** |
| **Decision Tree** | **87.00%** | **0.9014** | **0.9143** | **0.9078** |

- **Selection Logic:** The system automatically picks the algorithm with the highest test accuracy (Logistic Regression at 90.00%) as the default engine.
- **Flexibility:** Users can also toggle between all four models in real time from the sidebar.

---

## 🚀 How to Run on Windows (Step-by-Step)

### Step 1: Open Windows Command Prompt
Press `Win + R`, type `cmd`, and press Enter.

### Step 2: Navigate to the Project Folder
```cmd
cd "c:\Users\Swati S Dandin\OneDrive\Desktop\simmmmmm\Student_Performance_Prediction_System"
```

### Step 3: Install Required Dependencies
```cmd
pip install -r requirements.txt
```

### Step 4 (Optional): Retrain Models from Command Line
```cmd
python train_model.py
```
*(This will train all 4 models and save the artifacts in `models/`)*

### Step 5: Launch the Streamlit Web Dashboard
```cmd
python -m streamlit run app.py
```
Once launched, your browser will automatically open:
`http://localhost:8501` (or `http://127.0.0.1:8501`)

---

## 🖥️ Dashboard Features

1. **📊 Dashboard Page:**
   - Real-time KPI Metric cards: Total Students, Pass Rate (%), Fail Rate (%), Cohort Attendance, Internal Average.
   - Interactive Pass/Fail donut chart and Academic Performance scatter plots.
2. **📈 Data Analysis Page:**
   - Raw dataset table with search and pagination.
   - Pearson correlation heatmap between academic parameters.
   - Bivariate scatter plots (Attendance vs Internals, Study Hours vs Outcome).
   - Descriptive statistics table (Mean, Std, Quartiles).
3. **🤖 Model Comparison Page:**
   - Side-by-side performance comparison bar charts.
   - Quantitative evaluation table (Accuracy, Precision, Recall, F1).
   - Interactive Confusion Matrix heatmap with True Negatives / True Positives breakdown.
4. **🎯 Student Prediction Page:**
   - Interactive sliders and number inputs for student study hours, attendance, previous marks, assignments, and internal assessment.
   - Instant Pass/Fail classification with confidence / probability gauge.
   - Actionable preventive recommendations when academic risk is detected.
5. **⚠️ At-Risk Students Page:**
   - Automatically parses all student records using the active ML model.
   - Flags vulnerable students with calculated failure risk scores.
   - Interactive severity and attendance filters.
   - One-click CSV export: `📥 Download At-Risk Student Action List (CSV)` for teacher/counselor follow-up.

---

## 🎓 College Viva & Interview Preparation Guide

### Q1: What is the main objective of this project?
**Answer:** The objective is to apply machine learning classification algorithms to predict student academic outcomes (Pass or Fail) early in the semester based on study habits, attendance, and continuous assessments, allowing educators to intervene proactively before final exams.

### Q2: Why did you choose classification instead of regression?
**Answer:** In academic administration, the immediate decision required is whether a student meets the qualifying benchmark or needs academic intervention. A binary classification (`Pass` vs `Fail`) directly answers this actionable question. Furthermore, classification models output prediction probabilities that reflect risk severity.

### Q3: What is Data Leakage and how did you prevent it?
**Answer:** Data leakage happens when information from the test dataset leaks into the training pipeline (e.g., computing mean and variance of the whole dataset before splitting). We prevented this by splitting the data first (80/20 stratified split) and fitting the `StandardScaler` **exclusively on the training data (`X_train`)**. The test set and new inputs are only transformed.

### Q4: Which evaluation metric is most important here?
**Answer:** While accuracy gives an overall picture (90.0%), **Recall on the Fail class** (and F1-Score) is especially crucial. A False Negative (a student who will fail but is predicted to pass) is dangerous because they miss out on remedial support. High recall ensures at-risk students are reliably detected.

### Q5: How do the four algorithms differ?
- **Logistic Regression:** A linear probabilistic classifier using the sigmoid function to map feature combinations to a pass probability.
- **Decision Tree:** A non-parametric rule-based model that recursively splits features based on Gini impurity.
- **Naive Bayes:** A probabilistic classifier applying Bayes' theorem assuming conditional independence among features.
- **Support Vector Machine (SVM):** Finds the optimal separating hyperplane that maximizes the margin between Pass and Fail classes in feature space.

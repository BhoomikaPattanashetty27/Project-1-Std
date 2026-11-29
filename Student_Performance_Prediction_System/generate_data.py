"""
generate_data.py
----------------
Generates a realistic synthetic student academic performance dataset.
This dataset simulates real-world academic performance factors:
- Study Hours per day
- Attendance percentage
- Previous semester/exam marks
- Assignment scores
- Internal assessment marks
- Final Result (Pass / Fail)

The relationship models real engineering student performance with realistic variance
and non-linear edge cases, avoiding trivial or synthetic artifacts.
"""

import numpy as np
import pandas as pd
import os

def generate_student_dataset(num_samples: int = 1000, random_seed: int = 42) -> pd.DataFrame:
    """
    Generates a realistic student performance dataset.
    """
    np.random.seed(random_seed)

    # 1. Generate Student IDs
    student_ids = [f"STU_{1000 + i}" for i in range(1, num_samples + 1)]

    # 2. Generate Realistic Academic Features
    # Study hours: Normal distribution centered around 4.5 hours, bounded [1.0, 10.0]
    study_hours = np.clip(np.random.normal(loc=4.5, scale=2.0, size=num_samples), 1.0, 10.0)
    study_hours = np.round(study_hours, 1)

    # Attendance: Beta distribution skewed towards higher attendance, bounded [45.0, 100.0]
    attendance = 45.0 + 55.0 * np.random.beta(a=5, b=2, size=num_samples)
    attendance = np.round(np.clip(attendance, 45.0, 100.0), 1)

    # Previous marks: Normal distribution centered around 65, bounded [30, 98]
    previous_marks = np.clip(np.random.normal(loc=65.0, scale=14.0, size=num_samples), 30.0, 98.0)
    previous_marks = np.round(previous_marks, 1)

    # Assignment marks: Correlated with study hours and attendance
    assignment_base = 0.4 * (study_hours / 10.0 * 100.0) + 0.4 * attendance + np.random.normal(0, 8, num_samples)
    assignments = np.clip(assignment_base, 35.0, 100.0)
    assignments = np.round(assignments, 1)

    # Internal marks: Correlated with previous marks, study hours, and attendance
    internal_base = (
        0.35 * previous_marks +
        0.25 * (study_hours / 10.0 * 100.0) +
        0.25 * attendance +
        np.random.normal(0, 7, num_samples)
    )
    internal_marks = np.clip(internal_base, 30.0, 100.0)
    internal_marks = np.round(internal_marks, 1)

    # 3. Determine Final Result (Pass / Fail)
    # Composite Academic Index (0 to 100)
    # Realistic academic weightage:
    # 30% Internal Marks, 25% Previous Marks, 20% Attendance, 15% Study Hours, 10% Assignments
    study_hours_scaled = (study_hours / 10.0) * 100.0
    composite_index = (
        0.30 * internal_marks +
        0.25 * previous_marks +
        0.20 * attendance +
        0.15 * study_hours_scaled +
        0.10 * assignments
    )

    # Realistic passing conditions:
    # Passing cutoff benchmark is ~58.0 composite, with attendance and internal requirements
    # Noise captures exam-day surprises (sickness, nervousness, lucky guesses)
    noise = np.random.normal(0, 4.0, num_samples)
    effective_score = composite_index + noise

    results = []
    for i in range(num_samples):
        # A student passes if composite score >= 58 and attendance >= 60 and internal >= 40
        # If composite score is very high (>= 72), student passes even if one component dipped slightly
        is_pass = False
        if effective_score[i] >= 70.0:
            is_pass = True
        elif effective_score[i] >= 56.0 and attendance[i] >= 60.0 and internal_marks[i] >= 42.0:
            is_pass = True
        else:
            is_pass = False

        results.append("Pass" if is_pass else "Fail")

    # Create DataFrame
    df = pd.DataFrame({
        "Student_ID": student_ids,
        "Study_Hours": study_hours,
        "Attendance": attendance,
        "Previous_Marks": previous_marks,
        "Assignments": assignments,
        "Internal_Marks": internal_marks,
        "Final_Result": results
    })

    return df

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(current_dir, "dataset.csv")
    df = generate_student_dataset(num_samples=1000)
    df.to_csv(output_path, index=False)
    print(f"Synthetic dataset generated successfully at: {output_path}")
    print(f"Total Records: {len(df)}")
    print(f"Class Distribution:\n{df['Final_Result'].value_counts(normalize=True) * 100}")

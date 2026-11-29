"""
preprocessing.py
----------------
Handles data loading, cleaning, validation, feature scaling,
and train-test splitting without data leakage.

Key safeguards:
1. Missing value imputation / cleaning.
2. Duplicate detection and removal.
3. Target encoding: 'Fail' -> 0, 'Pass' -> 1.
4. StandardScaler fitted strictly on training data (X_train).
5. Stratified train-test split (80/20).
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict, Any, List

# Standard feature columns used for modeling
FEATURE_COLUMNS = [
    "Study_Hours",
    "Attendance",
    "Previous_Marks",
    "Assignments",
    "Internal_Marks"
]

TARGET_COLUMN = "Final_Result"

# Mapping for binary classification
LABEL_MAPPING = {"Fail": 0, "Pass": 1}
REVERSE_LABEL_MAPPING = {0: "Fail", 1: "Pass"}

def load_data(filepath: str) -> pd.DataFrame:
    """
    Loads dataset from CSV file.
    """
    if not filepath or not pd.io.common.file_exists(filepath):
        raise FileNotFoundError(f"Dataset file not found at: {filepath}")
    return pd.read_csv(filepath)

def check_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Inspects missing values, duplicates, and column summary.
    """
    missing_counts = df.isnull().sum().to_dict()
    duplicate_count = int(df.duplicated(subset=["Student_ID"] if "Student_ID" in df.columns else None).sum())
    
    return {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "missing_values": missing_counts,
        "duplicate_count": duplicate_count,
        "has_missing": any(v > 0 for v in missing_counts.values()),
        "has_duplicates": duplicate_count > 0
    }

def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Cleans dataset by removing duplicates and imputing any missing values.
    Returns cleaned dataframe and a summary of actions taken.
    """
    df_clean = df.copy()
    initial_rows = len(df_clean)

    # 1. Remove duplicate student records if any
    if "Student_ID" in df_clean.columns:
        df_clean = df_clean.drop_duplicates(subset=["Student_ID"], keep="first")
    else:
        df_clean = df_clean.drop_duplicates()
    
    duplicates_removed = initial_rows - len(df_clean)

    # 2. Impute missing numerical features with median
    imputed_count = 0
    for col in FEATURE_COLUMNS:
        if col in df_clean.columns:
            if df_clean[col].isnull().any():
                imputed_count += int(df_clean[col].isnull().sum())
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    # 3. Handle missing target if any
    if TARGET_COLUMN in df_clean.columns and df_clean[TARGET_COLUMN].isnull().any():
        df_clean = df_clean.dropna(subset=[TARGET_COLUMN])

    summary = {
        "initial_rows": initial_rows,
        "cleaned_rows": len(df_clean),
        "duplicates_removed": duplicates_removed,
        "imputed_missing_values": imputed_count
    }
    return df_clean, summary

def split_and_scale_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Prepares train-test split and scales features.
    CRITICAL: StandardScaler is fitted ONLY on X_train to prevent data leakage.
    
    Returns:
        dict containing:
        - X_train, X_test (scaled DataFrames/arrays)
        - X_train_raw, X_test_raw (unscaled DataFrames)
        - y_train, y_test (Series/arrays)
        - scaler (fitted StandardScaler)
        - feature_names (List[str])
    """
    # Extract features and target
    X_raw = df[FEATURE_COLUMNS].copy()
    y_raw = df[TARGET_COLUMN].map(LABEL_MAPPING)

    if y_raw.isnull().any():
        raise ValueError("Target column contains unmapped or invalid labels.")

    # Train-test split with stratification to maintain class balance
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw,
        y_raw,
        test_size=test_size,
        random_state=random_state,
        stratify=y_raw
    )

    # Fit scaler strictly on training data
    scaler = StandardScaler()
    scaler.fit(X_train_raw)

    # Transform both train and test sets
    X_train_scaled = pd.DataFrame(
        scaler.transform(X_train_raw),
        columns=FEATURE_COLUMNS,
        index=X_train_raw.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test_raw),
        columns=FEATURE_COLUMNS,
        index=X_test_raw.index
    )

    return {
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "X_train_raw": X_train_raw,
        "X_test_raw": X_test_raw,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "feature_names": FEATURE_COLUMNS
    }

def transform_single_input(
    input_values: Dict[str, float],
    scaler: StandardScaler
) -> pd.DataFrame:
    """
    Transforms a single student input dictionary using the pre-fitted scaler
    while preserving feature names to eliminate sklearn warnings.
    """
    df_single = pd.DataFrame([input_values], columns=FEATURE_COLUMNS)
    scaled_array = scaler.transform(df_single)
    return pd.DataFrame(scaled_array, columns=FEATURE_COLUMNS)

"""Loading, cleaning, filtering and describing the heart disease data."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TARGET = "Heart Disease"

NUMERIC_FEATURES = ["Age", "BP", "Cholesterol", "Max HR", "ST depression"]

DATA_DICTIONARY = {
    "Age": "Patient age in years",
    "Sex": "0 = female, 1 = male",
    "Chest pain type": "1 = typical angina, 2 = atypical, 3 = non-anginal, 4 = asymptomatic",
    "BP": "Resting blood pressure (mmHg)",
    "Cholesterol": "Serum cholesterol (mg/dL)",
    "FBS over 120": "Fasting blood sugar above 120 mg/dL (0 = no, 1 = yes)",
    "EKG results": "Resting EKG (0 = normal, 1 = ST-T abnormality, 2 = LV hypertrophy)",
    "Max HR": "Maximum heart rate achieved",
    "Exercise angina": "Angina induced by exercise (0 = no, 1 = yes)",
    "ST depression": "ST segment depression induced by exercise",
    "Slope of ST": "Slope of the ST segment (1 = upsloping, 2 = flat, 3 = downsloping)",
    "Number of vessels fluro": "Major vessels seen on fluoroscopy (0-3)",
    "Thallium": "Thallium test (3 = normal, 6 = fixed defect, 7 = reversible defect)",
    "Heart Disease": "Target: Presence or Absence",
}


def load_data(filename="heart_disease.csv"):
    """Read the dataset, accepting the file name it was uploaded under."""
    candidates = [ROOT / filename, *sorted(ROOT.glob("Heart_Disease_Prediction*.csv"))]
    for path in candidates:
        if path.is_file():
            return pd.read_csv(path)
    raise FileNotFoundError(f"No dataset found: expected {filename} next to app.py")


def preprocess_data(df):
    """Fill gaps (median for numbers, most common value otherwise) and encode the target."""
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    for column in df.columns:
        if df[column].isnull().any():
            if pd.api.types.is_numeric_dtype(df[column]):
                df[column] = df[column].fillna(df[column].median())
            else:
                df[column] = df[column].fillna(df[column].mode().iloc[0])
    df["Heart_Disease_Binary"] = (df[TARGET].astype(str).str.strip() == "Presence").astype(int)
    return df


def risk_factor_count(df):
    """How many of the dashboard's listed risk factors each patient has."""
    flags = [
        df["Age"] > 60,
        df["BP"] > 140,
        df["Cholesterol"] > 240,
        df["Max HR"] < 100,
        df["ST depression"] > 1.5,
        df["Exercise angina"] == 1,
        df["Number of vessels fluro"] > 0,
    ]
    return sum(flag.astype(int) for flag in flags)


def get_risk_categories(df):
    """Low risk: 0-1 factors. Moderate: 2-3. High: 4 or more."""
    df = df.copy()
    df["Risk_Category"] = pd.cut(
        risk_factor_count(df), bins=[-1, 1, 3, 99], labels=["Low Risk", "Moderate Risk", "High Risk"]
    ).astype(str)
    return df


def get_filtered_data(df, filters):
    mask = (
        df["Age"].between(*filters["age_range"])
        & df["Sex"].isin(filters["sex"])
        & df["Chest pain type"].isin(filters["chest_pain_type"])
        & df["Max HR"].between(*filters["max_hr_range"])
        & df["Cholesterol"].between(*filters["cholesterol_range"])
        & df["BP"].between(*filters["bp_range"])
    )
    return df[mask].copy()


def get_data_summary(df):
    return {
        "patients": len(df),
        "prevalence": float(df["Heart_Disease_Binary"].mean()) if len(df) else 0.0,
        "missing": int(df.isnull().sum().sum()),
    }

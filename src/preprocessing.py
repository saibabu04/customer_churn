import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

NUMERIC_FEATURES = [
    "temperature",
    "vibration",
    "rotational_speed",
    "pressure",
    "operating_hours",
    "workload",
    "maintenance_days",
    "previous_failures",
    "temperature_stress",
    "vibration_stress",
    "maintenance_risk",
    "workload_stress",
    "combined_stress"
]

CATEGORICAL_FEATURES = ["machine_type"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

def build_preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    return preprocessor


def prepare_training_data(df):
    X = df[FEATURES].copy()
    y = (df["failure"] == "High").astype(int)

    return X, y

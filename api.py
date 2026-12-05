from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict
from pathlib import Path
import joblib
import pandas as pd

from src.feature_engineering import create_features
from src.preprocessing import FEATURES

BASE = Path(__file__).resolve().parent

model_path = BASE / "models/production/model.pkl"
preprocessor_path = BASE / "models/production/preprocessor.pkl"

model = joblib.load(model_path)
preprocessor = joblib.load(preprocessor_path)

app = FastAPI(
    title="Industrial Machine Failure Prediction API",
    version="1.0"
)

class MachineInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature: float = Field(ge=0, le=150)
    vibration: float = Field(ge=0, le=20)
    rotational_speed: float = Field(gt=0, le=5000)
    pressure: float = Field(ge=0, le=150)
    operating_hours: float = Field(ge=0, le=24)
    workload: float = Field(ge=0, le=100)
    maintenance_days: int = Field(ge=0, le=3650)
    previous_failures: int = Field(ge=0, le=100)
    machine_type: str = "Motor"

    @classmethod
    def validate_machine_type(cls, value):
        return value

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: MachineInput):
    df = pd.DataFrame([data.model_dump()])

    df = create_features(df)

    X = df[FEATURES]

    transformed = preprocessor.transform(X)

    prediction = int(model.predict(transformed)[0])

    risk = "High" if prediction == 1 else "Normal"

    return {
        "prediction": risk,
        "failure_risk": risk
    }

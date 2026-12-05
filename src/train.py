import pandas as pd
import mlflow
import mlflow.sklearn
import joblib

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score

from src.preprocessing import build_preprocessor, prepare_training_data

BASE = Path(__file__).resolve().parent.parent

mlflow.set_tracking_uri(f"sqlite:///{BASE / 'mlflow.db'}")
mlflow.set_experiment("Industrial_Machine_Failure")

def train_model(version):
    file = BASE / f"feature_store/features_{version}.csv"

    df = pd.read_csv(file)

    X, y = prepare_training_data(df)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor()

    X_train = preprocessor.fit_transform(X_train)
    X_val = preprocessor.transform(X_val)

    if version == "v1":
        model = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )
        model_name = "Logistic Regression"
    else:
        model = RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            class_weight="balanced",
            random_state=42
        )
        model_name = "Random Forest"

    with mlflow.start_run(run_name=f"{model_name}_{version}"):
        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        precision = precision_score(
            y_val, predictions, zero_division=0
        )

        recall = recall_score(
            y_val, predictions, zero_division=0
        )

        f1 = f1_score(
            y_val, predictions, zero_division=0
        )

        mlflow.log_param("model", model_name)
        mlflow.log_param("dataset_version", version)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)

        mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name="MachineFailurePredictor",
        skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        artifact_dir = BASE / "models" / (
            "baseline" if version == "v1" else "production"
        )

        artifact_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(preprocessor, artifact_dir / "preprocessor.pkl")
        joblib.dump(model, artifact_dir / "model.pkl")

        print(f"\n{model_name} - {version}")
        print("Precision:", precision)
        print("Recall:", recall)
        print("F1 Score:", f1)

        return f1


def main():
    train_model("v1")
    train_model("v2")


if __name__ == "__main__":
    main()

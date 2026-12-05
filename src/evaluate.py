import pandas as pd
import joblib
import mlflow
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

BASE = Path(__file__).resolve().parent.parent

def evaluate_model(model_type, label):
    model_dir = BASE / "models" / model_type

    model = joblib.load(model_dir / "model.pkl")
    preprocessor = joblib.load(model_dir / "preprocessor.pkl")

    df = pd.read_csv(BASE / "data/evaluation/heldout.csv")

    from src.feature_engineering import create_features

    df = create_features(df)

    from src.preprocessing import prepare_training_data

    X, y = prepare_training_data(df)

    X_processed = preprocessor.transform(X)

    predictions = model.predict(X_processed)

    precision = precision_score(y, predictions, zero_division=0)
    recall = recall_score(y, predictions, zero_division=0)
    f1 = f1_score(y, predictions, zero_division=0)

    print("\nMODEL:", label)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    print("\nClassification Report:")
    print(classification_report(
        y, predictions,
        labels=[0, 1],
        target_names=["Normal", "High"],
        zero_division=0
    ))

    cm = confusion_matrix(y, predictions, labels=[0, 1])

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "High"],
        yticklabels=["Normal", "High"]
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"{label} Confusion Matrix")

    output = BASE / "reports" / f"{model_type}_confusion_matrix.png"
    plt.savefig(output, bbox_inches="tight")
    plt.close()

    results = []

    for condition in ["normal", "high"]:
        mask = df["condition"] == condition

        p = precision_score(y[mask], predictions[mask], zero_division=0)
        r = recall_score(y[mask], predictions[mask], zero_division=0)
        f = f1_score(y[mask], predictions[mask], zero_division=0)

        results.append({
            "model": label,
            "condition": condition,
            "precision": p,
            "recall": r,
            "f1_score": f
        })

    return results


def main():
    all_results = []

    all_results.extend(
        evaluate_model("baseline", "Logistic Regression V1")
    )

    all_results.extend(
        evaluate_model("production", "Random Forest V2")
    )

    results = pd.DataFrame(all_results)

    results.to_csv(
        BASE / "reports/model_comparison.csv",
        index=False
    )

    print("\nMODEL COMPARISON")
    print(results.to_string(index=False))

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()

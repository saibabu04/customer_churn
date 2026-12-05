import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

def create_features(df):
    df = df.copy()

    df["temperature_stress"] = df["temperature"] / 100
    df["vibration_stress"] = df["vibration"] / 10
    df["maintenance_risk"] = df["maintenance_days"] / 90
    df["workload_stress"] = df["workload"] / 100

    df["combined_stress"] = (
        df["temperature_stress"] * 0.30
        + df["vibration_stress"] * 0.25
        + df["workload_stress"] * 0.30
        + df["maintenance_risk"] * 0.15
    )

    return df


def main():
    v1 = pd.read_csv(BASE / "data/v1/machines_v1.csv")
    v2 = pd.read_csv(BASE / "data/v2/machines_v2.csv")

    features_v1 = create_features(v1)
    features_v2 = create_features(v2)

    features_v1.to_csv(
        BASE / "feature_store/features_v1.csv", index=False
    )

    features_v2.to_csv(
        BASE / "feature_store/features_v2.csv", index=False
    )

    print("FEATURE ENGINEERING COMPLETED")
    print("V1 features:", features_v1.shape)
    print("V2 features:", features_v2.shape)

    print("\nGenerated features:")
    print([
        "temperature_stress",
        "vibration_stress",
        "maintenance_risk",
        "workload_stress",
        "combined_stress"
    ])

    print("\nFeature preview:")
    print(features_v2.head())


if __name__ == "__main__":
    main()

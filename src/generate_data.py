import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

BASE = Path(__file__).resolve().parent.parent

def generate_records(n, condition, start_id):
    stress = condition == "high"

    temperature = np.random.normal(
        86 if stress else 67, 8, n
    ).clip(50, 115)

    vibration = np.random.normal(
        6.5 if stress else 2.7, 1.2, n
    ).clip(0.5, 11)

    workload = np.random.uniform(
        75 if stress else 35, 100 if stress else 75, n
    )

    operating_hours = np.random.uniform(
        12 if stress else 2, 24 if stress else 12, n
    )

    rotational_speed = np.random.normal(
        2100 if stress else 1500, 250, n
    ).clip(500, 3000)

    pressure = np.random.normal(
        55 if stress else 30, 10, n
    ).clip(10, 90)

    maintenance_days = np.random.randint(
        20 if stress else 1, 100, n
    )

    previous_failures = np.random.poisson(
        1.8 if stress else 0.5, n
    ).clip(0, 6)

    machine_type = np.random.choice(
        ["Motor", "Pump", "Compressor"], n
    )

    logit = (
        -5.2
        + 0.055 * (temperature - 65)
        + 0.55 * (vibration - 2)
        + 0.035 * (workload - 50)
        + 0.012 * (maintenance_days - 20)
        + 0.65 * previous_failures
        + 0.0005 * (rotational_speed - 1500)
        + 0.025 * (operating_hours - 8)
    )

    probability = 1 / (1 + np.exp(-logit))
    failure = np.random.binomial(1, probability, n)

    df = pd.DataFrame({
        "machine_id": [
            f"M{i:04d}" for i in range(start_id, start_id + n)
        ],
        "machine_type": machine_type,
        "temperature": temperature,
        "vibration": vibration,
        "rotational_speed": rotational_speed,
        "pressure": pressure,
        "operating_hours": operating_hours,
        "workload": workload,
        "maintenance_days": maintenance_days,
        "previous_failures": previous_failures,
        "failure": np.where(failure == 1, "High", "Normal"),
        "condition": condition
    })

    sensor_columns = [
        "temperature", "vibration", "pressure"
    ]

    for column in sensor_columns:
        missing = np.random.choice(
            df.index, size=max(1, int(n * 0.02)), replace=False
        )
        df.loc[missing, column] = np.nan

    return df


def main():
    v1 = generate_records(300, "normal", 1)

    stress_records = generate_records(150, "high", 301)

    v2 = pd.concat(
        [v1, stress_records],
        ignore_index=True
    )

    heldout_normal = generate_records(100, "normal", 1001)
    heldout_high = generate_records(100, "high", 1101)

    heldout = pd.concat(
        [heldout_normal, heldout_high],
        ignore_index=True
    )

    v1.to_csv(BASE / "data/v1/machines_v1.csv", index=False)

    v2.to_csv(BASE / "data/v2/machines_v2.csv", index=False)

    heldout.to_csv(
        BASE / "data/evaluation/heldout.csv", index=False
    )

    history = """
DATASET VERSION HISTORY

V1:
300 normal workload training records.

V2:
450 training records.
Contains all V1 records and 150 additional high workload records.

HELD-OUT EVALUATION:
200 separate records.
100 normal workload and 100 high workload.
Excluded from training and validation.

Random seed: 42
Target: failure (Normal / High)
"""

    (BASE / "data/version_history.md").write_text(history)

    print("DATASET GENERATION COMPLETED")
    print("V1 records:", len(v1))
    print("V2 records:", len(v2))
    print("Held-out records:", len(heldout))

    print("\nV1 distribution:")
    print(v1["failure"].value_counts())

    print("\nV2 distribution:")
    print(v2["failure"].value_counts())

    print("\nEvaluation distribution:")
    print(heldout.groupby("condition")["failure"].value_counts())


if __name__ == "__main__":
    main()

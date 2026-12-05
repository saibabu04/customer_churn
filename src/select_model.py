import pandas as pd
from pathlib import Path
import json

BASE = Path(__file__).resolve().parent.parent

def main():
    results = pd.read_csv(BASE / "reports/model_comparison.csv")

    normal = results[results["condition"] == "normal"]
    high = results[results["condition"] == "high"]

    print("\nNORMAL WORKLOAD RESULTS")
    print(normal.to_string(index=False))

    print("\nHIGH WORKLOAD RESULTS")
    print(high.to_string(index=False))

    summary = results.groupby("model")["f1_score"].mean()

    print("\nAVERAGE CONDITION F1")
    print(summary)

    selected = summary.idxmax()

    print("\nSELECTED MODEL:", selected)

    output = {
        "selected_model": selected,
        "selection_metric": "Mean positive-class F1 across conditions"
    }

    (BASE / "reports/production_selection.json").write_text(
        json.dumps(output, indent=4)
    )


if __name__ == "__main__":
    main()

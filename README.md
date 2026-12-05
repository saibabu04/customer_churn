# Industrial Machine Failure Prediction – MLOps

## Project Overview

This project implements an end-to-end Machine Learning Operations (MLOps) pipeline for predicting industrial machine failures using machine operating conditions and historical maintenance information.

The system integrates dataset versioning, data preprocessing, feature engineering, model training, experiment tracking, model evaluation, workflow orchestration, API deployment, and automated testing.

## Problem Statement

Unexpected industrial machine failures can cause production downtime, financial losses, and maintenance delays.

The objective is to build a machine learning system that predicts potential machine failures using operating parameters such as temperature, vibration, rotational speed, pressure, workload, operating hours, maintenance history, and previous failures.

## Objectives

- Generate synthetic industrial machine datasets.
- Maintain V1 and V2 dataset versions.
- Implement automated data preprocessing.
- Perform feature engineering and maintain a feature store.
- Train and compare multiple machine learning models.
- Track experiments using MLflow.
- Automate workflows using Prefect.
- Deploy the prediction model using FastAPI.
- Perform automated testing using Pytest and GitHub Actions.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data processing |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning |
| MLflow | Experiment tracking and model registry |
| Prefect | Workflow orchestration |
| FastAPI | Model deployment API |
| Uvicorn | API server |
| Pytest | Automated testing |
| Git and GitHub | Version control |
| GitHub Actions | Continuous integration |

## Project Architecture

```text
Synthetic Data Generation
          |
          v
   Dataset Versioning
       V1 and V2
          |
          v
  Data Preprocessing
          |
          v
  Feature Engineering
          |
          v
     Feature Store
          |
          v
    Model Training
     /         \
    v           v
Baseline     Updated Model
     \         /
          v
   MLflow Tracking
          |
          v
    Model Evaluation
          |
          v
   Production Model
          |
          v
       FastAPI
     /health
     /predict
          |
          v
 Machine Failure Prediction

Prefect: Workflow Automation
GitHub Actions: Automated Testing
```

## Dataset Description

Synthetic datasets are generated to represent industrial machine operating conditions.

### Dataset V1
- Contains normal workload machine records.
- Used to train the baseline model.
- Establishes initial model performance.

### Dataset V2
- Extends V1 with additional high-workload records.
- Used for model retraining.
- Helps evaluate model performance under different workload conditions.

### Dataset Features

| Feature | Description |
|---|---|
| machine_id | Unique machine identifier |
| machine_type | Type of machine |
| temperature | Machine temperature |
| vibration | Machine vibration level |
| rotational_speed | Rotational speed |
| pressure | Operating pressure |
| operating_hours | Operating hours |
| workload | Machine workload |
| maintenance_days | Days since maintenance |
| previous_failures | Historical failure count |

### Target Variable
- Normal: No failure.
- High: Failure condition.

A separate held-out evaluation dataset is maintained for final model assessment.

## Feature Engineering

The project generates additional features from machine operating parameters:

- Temperature Stress
- Vibration Stress
- Maintenance Risk
- Workload Stress
- Combined Stress

The same feature engineering logic is reused during model training and inference.

## Machine Learning Models

Two machine learning models are implemented:

1. Logistic Regression – Baseline model trained using V1.
2. Random Forest Classifier – Updated model trained using V2.

### Evaluation Metrics

- Precision
- Recall
- Positive-class F1-score
- Confusion Matrix
- Normal workload performance
- High workload performance

Model selection is performed using validation data, while held-out data is reserved for final evaluation.

## MLOps Implementation

**1. Dataset Versioning**

Maintains separate V1 and V2 datasets to support model development and retraining.

**2. Automated Preprocessing**

Handles missing values, numerical scaling, and categorical encoding.

**3. Feature Store**

Stores reusable engineered features for model training and inference.

**4. Experiment Tracking**

MLflow records experiment parameters, evaluation metrics, and model artifacts.

**5. Model Registry**

Registers trained model versions.

**6. Workflow Orchestration**

Prefect automates dataset generation, feature engineering, training, and evaluation.

**7. Model Deployment**

FastAPI provides REST endpoints for machine failure predictions.

**8. Automated Testing**

Pytest validates API functionality and invalid input handling. GitHub Actions automates testing.

## Project Structure

```text
Industrial-Machine-Failure-MLOps/
│
├── .github/
│   └── workflows/
│       └── mlops.yml
│
├── data/
│   ├── v1/
│   ├── v2/
│   ├── evaluation/
│   └── version_history.md
│
├── feature_store/
│   ├── features_v1.csv
│   └── features_v2.csv
│
├── models/
│   ├── baseline/
│   ├── production/
│   └── candidates/
│
├── reports/
│   ├── model_comparison.csv
│   ├── baseline_confusion_matrix.png
│   └── production_confusion_matrix.png
│
├── screenshots/
│
├── src/
│   ├── generate_data.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── select_model.py
│   ├── pipeline.py
│   └── generate_report.py
│
├── tests/
│   ├── conftest.py
│   └── test_api.py
│
├── api.py
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/saibabu04/customer_churn.git
cd customer_churn
```

### 2. Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run MLOps Pipeline

```bash
python -m src.pipeline
```

### 5. Start FastAPI Server

```bash
uvicorn api:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

Health endpoint:

http://127.0.0.1:8000/health

Prediction endpoint:

http://127.0.0.1:8000/predict

### 6. Run Automated Tests

```bash
python -m pytest -v
```

### 7. Launch MLflow Dashboard

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Dashboard:

http://127.0.0.1:5000

## Results and Evaluation

The baseline and updated models are compared using a common held-out evaluation dataset.

Evaluation includes precision, recall, F1-score, confusion matrices, and performance under normal and high workload conditions.

Refer to the `reports/` directory for evaluation results and visualizations.

## Screenshots

The `screenshots/` directory contains project execution evidence, including:

- Dataset generation and versioning.
- Feature-store creation.
- MLflow experiment tracking.
- Prefect workflow execution.
- API documentation and testing.

## Future Enhancements

- Integrate real industrial sensor datasets.
- Deploy the application using Docker.
- Implement cloud-based model serving.
- Introduce real-time sensor monitoring.
- Implement automated model retraining.
- Add continuous model performance monitoring.

## Conclusion

This project demonstrates an end-to-end MLOps workflow for industrial machine failure prediction. It combines machine learning, dataset versioning, feature engineering, experiment tracking, workflow orchestration, API deployment, and automated testing into a reproducible pipeline.

## Author

**Sai Babu Padusuri**

Computer Science and Engineering  
Vignan's Foundation for Science, Technology and Research (VFSTR)

GitHub: https://github.com/saibabu04

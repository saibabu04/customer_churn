from prefect import flow, task
import subprocess
import sys

@task
def generate_datasets():
    subprocess.run(
        [sys.executable, "-m", "src.generate_data"],
        check=True
    )

@task
def generate_features():
    subprocess.run(
        [sys.executable, "-m", "src.feature_engineering"],
        check=True
    )

@task
def train_models():
    subprocess.run(
        [sys.executable, "-m", "src.train"],
        check=True
    )

@task
def evaluate_models():
    subprocess.run(
        [sys.executable, "-m", "src.evaluate"],
        check=True
    )

@flow(name="Industrial Machine Failure MLOps")
def mlops_pipeline():
    generate_datasets()
    generate_features()
    train_models()
    evaluate_models()

if __name__ == "__main__":
    mlops_pipeline()

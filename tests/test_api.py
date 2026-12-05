from fastapi.testclient import TestClient
from api import app

client = TestClient(app)

VALID_DATA = {
    "temperature": 65,
    "vibration": 2.1,
    "rotational_speed": 1500,
    "pressure": 30,
    "operating_hours": 5,
    "workload": 45,
    "maintenance_days": 10,
    "previous_failures": 0,
    "machine_type": "Motor"
}

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_valid_prediction():
    response = client.post("/predict", json=VALID_DATA)
    assert response.status_code == 200
    assert response.json()["prediction"] in ["Normal", "High"]

def test_negative_operating_hours():
    data = VALID_DATA.copy()
    data["operating_hours"] = -5
    response = client.post("/predict", json=data)
    assert response.status_code == 422

def test_invalid_temperature():
    data = VALID_DATA.copy()
    data["temperature"] = -20
    response = client.post("/predict", json=data)
    assert response.status_code == 422

def test_invalid_workload():
    data = VALID_DATA.copy()
    data["workload"] = 150
    response = client.post("/predict", json=data)
    assert response.status_code == 422

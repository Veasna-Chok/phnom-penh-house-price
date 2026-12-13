from fastapi.testclient import TestClient
from src.app import app

client = TestClient(app)

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "predict_endpoint" in response.json()

def test_predict_valid_house():
    payload = {
        "district": "Boeung Keng Kang",
        "area_sqm": 100.0,
        "bedrooms": 3,
        "bathrooms": 3
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["district"] == "Boeung Keng Kang"
    assert data["estimated_price_usd"] > 50000

def test_predict_negative_area():
    payload = {
        "district": "Sen Sok",
        "area_sqm": -50.0,
        "bedrooms": 2,
        "bathrooms": 2
    }
    response = client.post("/predict", json=payload)
    # ត្រូវតែឆ្លើយកំហុស 422 Validation Error ពេលបញ្ចូលទំហំអវិជ្ជមាន
    assert response.status_code == 422

def test_predict_zero_area():
    payload = {
        "district": "Sen Sok",
        "area_sqm": 0,
        "bedrooms": 2,
        "bathrooms": 2
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

def test_predict_invalid_district():
    payload = {
        "district": "Siem Reap",
        "area_sqm": 100.0,
        "bedrooms": 2,
        "bathrooms": 2
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 400
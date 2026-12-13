import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

app = FastAPI(
    title="Phnom Penh House Price Prediction API",
    description="API សម្រាប់ព្យាករតម្លៃផ្ទះក្នុងរាជធានីភ្នំពេញ ដោយប្រើ Linear Regression",
    version="1.0.0"
)

# ទាញយកម៉ូដែលដែលបាន Train រួច
MODEL_PATH = os.path.join("models", "house_price_model.joblib")
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"រកមិនឃើញម៉ូដែលនៅ {MODEL_PATH} ទេ! សូម Run src/train.py ជាមុនសិន។")

model = joblib.load(MODEL_PATH)

VALID_DISTRICTS = {
    "Chamkarmon", "Daun Penh", "7 Makara", "Toul Kork", "Boeung Keng Kang",
    "Sen Sok", "Chroy Changvar", "Meanchey", "Russey Keo", "Chbar Ampov",
    "Por Senchey", "Dangkao", "Prek Pnov", "Kamboul"
}

class HousePredictionRequest(BaseModel):
    district: str = Field(..., example="Sen Sok", description="ឈ្មោះខណ្ឌនៅរាជធានីភ្នំពេញ")
    area_sqm: float = Field(..., example=120.0, description="ទំហំផ្ទះគិតជាម៉ែត្រការ៉េ (ត្រូវតែធំជាង 0)")
    bedrooms: int = Field(default=3, example=3, description="ចំនួនបន្ទប់គេង")
    bathrooms: int = Field(default=3, example=3, description="ចំនួនបន្ទប់ទឹក")

    @field_validator("area_sqm")
    @classmethod
    def validate_area(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("ទំហំផ្ទះ (area_sqm) មិនអាចតូចជាង ឬស្មើ 0 បានទេ! សូមបញ្ចូលលេខវិជ្ជមាន។")
        if value > 10000:
            raise ValueError("ទំហំផ្ទះ (area_sqm) ធំហួសពីដែនកំណត់ (អតិបរមា 10,000 sqm)។")
        return value

    @field_validator("bedrooms", "bathrooms")
    @classmethod
    def validate_rooms(cls, value: int) -> int:
        if value < 1:
            raise ValueError("ចំនួនបន្ទប់ត្រូវតែមានយ៉ាងតិច 1។")
        return value

@app.get("/")
def root():
    return {
        "message": "សូមស្វាគមន៍មកកាន់ API ព្យាករតម្លៃផ្ទះនៅភ្នំពេញ!",
        "docs_url": "/docs",
        "predict_endpoint": "POST /predict"
    }

@app.post("/predict")
def predict_house_price(request: HousePredictionRequest):
    # ពិនិត្យឈ្មោះខណ្ឌឱ្យត្រឹមត្រូវ
    if request.district not in VALID_DISTRICTS:
        raise HTTPException(
            status_code=400,
            detail=f"ឈ្មោះខណ្ឌ '{request.district}' មិនត្រឹមត្រូវទេ។ ខណ្ឌដែលអនុញ្ញាតមាន៖ {sorted(list(VALID_DISTRICTS))}"
        )

    # រៀបចំទិន្នន័យជា DataFrame ឱ្យត្រូវតាមទម្រង់ពេល Train
    input_df = pd.DataFrame([{
        "district": request.district,
        "area_sqm": request.area_sqm,
        "bedrooms": request.bedrooms,
        "bathrooms": request.bathrooms
    }])

    predicted_price = float(model.predict(input_df)[0])
    # ការពារករណីតម្លៃទាបពេក
    estimated_price = round(max(predicted_price, 15000.0), 2)

    return {
        "district": request.district,
        "area_sqm": request.area_sqm,
        "bedrooms": request.bedrooms,
        "bathrooms": request.bathrooms,
        "estimated_price_usd": estimated_price,
        "currency": "USD"
    }
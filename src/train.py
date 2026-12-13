import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

def train_and_evaluate():
    # ១. ទាញយកទិន្នន័យពី data/phnom_penh_houses.csv
    data_path = os.path.join("data", "phnom_penh_houses.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"រកមិនឃើញ File ទិន្នន័យនៅ {data_path} ទេ! សូម Run generate_data.py ជាមុនសិន។")

    df = pd.read_csv(data_path)
    print(f"📊 ទិន្នន័យសរុប៖ {len(df)} ជួរ")

    # ២. សម្អាតទិន្នន័យបឋម (លុបទិន្នន័យខុសប្រក្រតី ប្រសិនបើមាន)
    df = df[df["price_usd"] > 0].copy()

    # កំណត់ Features (X) និង Target (y)
    # យើងប្រើ district, area_sqm, bedrooms, bathrooms ដើម្បីទាយ price_usd
    feature_cols = ["district", "area_sqm", "bedrooms", "bathrooms"]
    X = df[feature_cols]
    y = df["price_usd"]

    # ៣. បែងចែកទិន្នន័យជា Train (80%) និង Test (20%) រក្សាទុកដាច់ដោយឡែក
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print(f"✂️ បែងចែកទិន្នន័យ៖ Train = {len(X_train)} ជួរ | Test = {len(X_test)} ជួរ\n")

    # ៤. បង្កើត Preprocessing Pipeline (បំពេញ Missing Values + One-Hot Encoding + Scaling)
    numeric_features = ["area_sqm", "bedrooms", "bathrooms"]
    categorical_features = ["district"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")), # បំពេញតម្លៃខ្វះដោយ Median
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    # ៥. បង្ហាត់ម៉ូដែល Baseline (ទាយដោយយកតម្លៃមធ្យម Mean នៃ y_train)
    baseline_model = DummyRegressor(strategy="mean")
    baseline_model.fit(X_train, y_train)
    y_pred_baseline = baseline_model.predict(X_test)

    baseline_mse = mean_squared_error(y_test, y_pred_baseline)
    baseline_rmse = np.sqrt(baseline_mse)
    baseline_r2 = r2_score(y_test, y_pred_baseline)

    print("=== ១. លទ្ធផលម៉ូដែលគោល (Baseline - Mean) ===")
    print(f"   • MSE  : {baseline_mse:,.2f}")
    print(f"   • RMSE : ${baseline_rmse:,.2f}")
    print(f"   • R²   : {baseline_r2:.4f}\n")

    # ៦. បង្ហាត់ម៉ូដែល Linear Regression តាមរយៈ Pipeline
    lr_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])

    lr_pipeline.fit(X_train, y_train)
    y_pred_lr = lr_pipeline.predict(X_test)

    # ៧. វាយតម្លៃម៉ូដែល Linear Regression លើទិន្នន័យ Test (ជំហាន 08)
    lr_mse = mean_squared_error(y_test, y_pred_lr)
    lr_rmse = np.sqrt(lr_mse)
    lr_mae = mean_absolute_error(y_test, y_pred_lr)
    lr_r2 = r2_score(y_test, y_pred_lr)

    print("=== ២. លទ្ធផលម៉ូដែល Linear Regression ===")
    print(f"   • MSE  : {lr_mse:,.2f}")
    print(f"   • RMSE : ${lr_rmse:,.2f}")
    print(f"   • MAE  : ${lr_mae:,.2f}")
    print(f"   • R²   : {lr_r2:.4f}\n")

    # ផ្ទៀងផ្ទាត់លក្ខខណ្ឌទទួលយក (Acceptance Criteria)
    if lr_r2 > baseline_r2 and lr_r2 > 0.70:
        print("✅ ជោគជ័យ៖ ម៉ូដែល Linear Regression ល្អជាង Baseline ដាច់ឆ្ងាយ!\n")
    else:
        print("⚠️ ព្រមាន៖ ម៉ូដែលមិនទាន់ល្អគ្រប់គ្រាន់ទេ។\n")

    # ៨. វិភាគករណីដែលម៉ូដែលទាយខុសច្រើនជាងគេ (Error Analysis - ជំហាន 08)
    error_df = X_test.copy()
    error_df["actual_price"] = y_test
    error_df["predicted_price"] = np.round(y_pred_lr, 2)
    error_df["abs_error"] = np.abs(error_df["actual_price"] - error_df["predicted_price"])
    error_df["pct_error"] = np.round((error_df["abs_error"] / error_df["actual_price"]) * 100, 2)

    print("=== ៣. ករណីទាយខុសច្រើនជាងគេទាំង ៥ (Top 5 Error Cases) ===")
    top_errors = error_df.sort_values(by="abs_error", ascending=False).head(5)
    print(top_errors.to_string(index=False))

    # ៩. រក្សាទុកម៉ូដែល និងរបាយការណ៍វាយតម្លៃទុកប្រើក្នុង API និង README
    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", "house_price_model.joblib")
    joblib.dump(lr_pipeline, model_path)

    metrics_report = {
        "baseline": {
            "mse": round(baseline_mse, 2),
            "rmse": round(baseline_rmse, 2),
            "r2": round(baseline_r2, 4)
        },
        "linear_regression": {
            "mse": round(lr_mse, 2),
            "rmse": round(lr_rmse, 2),
            "mae": round(lr_mae, 2),
            "r2": round(lr_r2, 4)
        },
        "valid_districts": sorted(df["district"].unique().tolist())
    }

    report_path = os.path.join("models", "metrics_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(metrics_report, f, indent=4, ensure_ascii=False)

    print(f"\n💾 បានរក្សាទុកម៉ូដែលនៅ៖ {model_path}")
    print(f"📄 បានរក្សាទុករបាយការណ៍វាយតម្លៃនៅ៖ {report_path}")

if __name__ == "__main__":
    train_and_evaluate()
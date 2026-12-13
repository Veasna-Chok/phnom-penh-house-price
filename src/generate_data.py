import os
import numpy as np
import pandas as pd

def generate_phnom_penh_housing_data(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)

    # ខណ្ឌទាំង ១៤ នៅរាជធានីភ្នំពេញ និងតម្លៃមូលដ្ឋានក្នុង ១ ម៉ែត្រការ៉េ (USD/sqm)
    districts_pricing = {
        "Chamkarmon": 2600,       # ចំការមន
        "Daun Penh": 2750,        # ដូនពេញ
        "7 Makara": 2400,         # ៧ មករា
        "Toul Kork": 2200,        # ទួលគោក
        "Boeung Keng Kang": 2900, # បឹងកេងកង
        "Sen Sok": 1450,          # សែនសុខ
        "Chroy Changvar": 1500,   # ជ្រោយចង្វារ
        "Meanchey": 1350,         # មានជ័យ
        "Russey Keo": 1250,       # ឫស្សីកែវ
        "Chbar Ampov": 1300,      # ច្បារអំពៅ
        "Por Senchey": 1050,      # ពោធិ៍សែនជ័យ
        "Dangkao": 950,           # ដង្កោ
        "Prek Pnov": 850,         # ព្រែកព្នៅ
        "Kamboul": 800            # កំបូល
    }

    districts = list(districts_pricing.keys())
    # កំណត់ប្រូបាប៊ីលីតេនៃការលក់ផ្ទះតាមខណ្ឌនីមួយៗ
    probabilities = [
        0.09, 0.06, 0.06, 0.10, 0.09,
        0.14, 0.08, 0.08, 0.06, 0.07,
        0.07, 0.05, 0.03, 0.02
    ]

    chosen_districts = np.random.choice(districts, size=n_samples, p=probabilities)
    
    # ទំហំផ្ទះគិតជាម៉ែត្រការ៉េ (ពី 45 sqm ដល់ 350 sqm)
    area_sqm = np.round(np.random.uniform(45, 350, size=n_samples), 1)
    
    # ចំនួនបន្ទប់គេង (អាស្រ័យលើទំហំផ្ទះ)
    bedrooms = np.clip(np.round(area_sqm / 45 + np.random.normal(0, 0.5, size=n_samples)), 1, 7).astype(int)
    
    # ចំនួនបន្ទប់ទឹក
    bathrooms = np.clip(bedrooms + np.random.choice([-1, 0, 1], size=n_samples, p=[0.2, 0.6, 0.2]), 1, 8).astype(int)

    # គណនាតម្លៃផ្ទះ (USD) ដោយផ្អែកលើខណ្ឌ ទំហំ បន្ទប់គេង និងកត្តាប្រែប្រួលទីផ្សារ (Noise)
    prices = []
    for i in range(n_samples):
        base_rate = districts_pricing[chosen_districts[i]]
        # តម្លៃសរុប = (ទំហំ * តម្លៃតាមខណ្ឌ) + (បន្ទប់គេង * $4,500) + ភាពលម្អៀងទីផ្សារ (±10%)
        raw_price = (area_sqm[i] * base_rate) + (bedrooms[i] * 4500)
        noise = np.random.normal(1.0, 0.08)
        final_price = round(raw_price * noise, -2) # បង្គត់ត្រឹមខ្ទង់រយដុល្លារ
        prices.append(max(final_price, 25000.0))

    df = pd.DataFrame({
        "house_id": [f"PP-{i+1:04d}" for i in range(n_samples)],
        "district": chosen_districts,
        "area_sqm": area_sqm,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "price_usd": prices
    })

    # បញ្ចូល Missing Values ចំនួន 2% ដោយចៃដន្យ ដើម្បីអនុវត្តការសម្អាតទិន្នន័យ (Data Cleaning)
    missing_indices_area = np.random.choice(df.index, size=int(n_samples * 0.02), replace=False)
    missing_indices_bed = np.random.choice(df.index, size=int(n_samples * 0.015), replace=False)
    df.loc[missing_indices_area, "area_sqm"] = np.nan
    df.loc[missing_indices_bed, "bedrooms"] = np.nan

    return df

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df_houses = generate_phnom_penh_housing_data(n_samples=1000)
    output_path = os.path.join("data", "phnom_penh_houses.csv")
    df_houses.to_csv(output_path, index=False)
    
    print(f"✅ បានបង្កើតទិន្នន័យចំនួន {len(df_houses)} ជួរ រក្សាទុកនៅ៖ {output_path}")
    print("\n--- ទិន្នន័យ ៥ ជួរដំបូង ---")
    print(df_houses.head())
    print("\n--- ពិនិត្យ Missing Values ---")
    print(df_houses.isnull().sum())
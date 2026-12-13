# 🏠 Phnom Penh House Price Prediction (ព្យាករតម្លៃផ្ទះក្នុងរាជធានីភ្នំពេញ)

គម្រោង End-to-End Data Science & Machine Learning សម្រាប់ប៉ាន់ស្មានតម្លៃផ្ទះនៅតាមខណ្ឌទាំង ១៤ ក្នុងរាជធានីភ្នំពេញ ដោយប្រើប្រាស់ម៉ូដែល **Linear Regression** និងដាក់ដំណើរការជា **REST API (FastAPI)**។

## ១. សេចក្តីថ្លែងបញ្ហា និងគោលដៅ (Problem Statement & Scope)
* **បញ្ហា៖** អ្នកទិញផ្ទះដំបូងពិបាកវាយតម្លៃថាតើតម្លៃផ្ទះណាមួយសមរម្យតាមទីតាំង និងទំហំ។
* **គោលដៅ៖** បង្កើតម៉ូដែលព្យាករដែលល្អជាងការប៉ាន់ស្មានមធ្យម (Baseline) និងបង្កើត API ដែលអាចឆ្លើយតបតម្លៃ និងចាប់កំហុសពេលបញ្ចូលទិន្នន័យមិនត្រឹមត្រូវ។
* **ទិន្នន័យ៖** ទិន្នន័យសិប្បនិម្មិត (Synthetic Dataset) ចំនួន ១,០០០ ជួរ គ្របដណ្តប់លើខណ្ឌទាំង ១៤ នៅភ្នំពេញ។

## ២. លទ្ធផលវាយតម្លៃម៉ូដែល (Model Evaluation)
* **Baseline (Mean Regressor):** $R^2 \approx 0.00$
* **Linear Regression:** $R^2 > 0.90$ (មានភាពត្រឹមត្រូវខ្ពស់ជាង Baseline ដាច់ឆ្ងាយ)

## ៣. របៀបដំឡើង និងដំណើរការ (Installation & Usage)

### ជំហានទី ១៖ ដំឡើងបរិស្ថាន (Setup)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install pandas numpy scikit-learn fastapi uvicorn joblib pytest httpx
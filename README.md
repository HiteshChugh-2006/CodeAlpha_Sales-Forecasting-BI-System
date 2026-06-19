# Sales Forecasting & Business Intelligence System

A production-ready end-to-end machine learning system for sales forecasting and business intelligence, built with Python, Scikit-Learn, XGBoost, LightGBM, and Streamlit.

---

## 🚀 Features

- **ML Models**: Linear Regression, Random Forest, XGBoost, LightGBM with hyperparameter tuning
- **Feature Engineering**: Lag features, rolling averages, seasonal indicators, trend features
- **EDA**: Sales trends, monthly & seasonal analysis, correlation heatmap
- **Dashboard**: Multi-page Streamlit app with Plotly interactive charts
- **KPI Cards**: Revenue, growth, forecast accuracy at a glance
- **Business Insights**: Automated recommendations from model results
- **Export**: Download forecast CSVs and executive HTML reports

---

## 📁 Project Structure

```
Sales_Forecasting_System/
├── dataset/          # Raw and processed data
├── models/           # Saved model artifacts (.pkl)
├── reports/          # HTML reports and CSV exports
├── pages/            # Streamlit multi-page app
│   ├── 1_Forecast.py
│   ├── 2_Analytics.py
│   ├── 3_Model_Performance.py
│   ├── 4_Business_Insights.py
│   └── 5_About_Project.py
├── src/              # Core ML pipeline modules
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── app.py            # Streamlit home page
├── main.py           # End-to-end ML pipeline runner
├── requirements.txt
├── runtime.txt
└── README.md
```

---

## ⚡ Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the ML Pipeline

```bash
python main.py
```

This will:
- Generate/load the dataset
- Run feature engineering
- Train and evaluate all 4 models
- Select the best model automatically
- Save model artifacts to `models/`
- Generate reports in `reports/`

### 3. Launch the Dashboard

```bash
streamlit run app.py
```

---

## 📊 Dataset

Uses a Rossmann-style store sales dataset:
- **1,115 stores** across multiple regions
- **~500,000+ rows** of daily sales data
- Store types (A, B, C, D), assortment levels, promotions, holidays

---

## 🤖 Models & Evaluation

| Model | RMSE | MAE | R² | MAPE |
|-------|------|-----|----|------|
| Linear Regression | — | — | — | — |
| Random Forest | — | — | — | — |
| **XGBoost** | — | — | — | — |
| LightGBM | — | — | — | — |

*(Metrics populated after running `main.py`)*

---

## 🌐 Deployment (Streamlit Cloud)

1. Push to GitHub
2. Connect repo on [share.streamlit.io](https://share.streamlit.io)
3. Set main file to `app.py`
4. Deploy — runtime and dependencies are auto-detected

---

## 🛠 Tech Stack

- **ML**: Scikit-Learn, XGBoost, LightGBM
- **Data**: Pandas, NumPy, SciPy
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Dashboard**: Streamlit
- **Serialization**: Joblib

---

## 📄 License

MIT License — Free for personal and commercial use.

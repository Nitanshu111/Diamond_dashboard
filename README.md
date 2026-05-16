# 💎 Diamond Price Predictor — Streamlit Dashboard

## Setup & Run

### 1. Place your model files
Make sure these two files are in **this same folder**:
- `scaler__1_.pkl`
- `linear_model.pkl`

### 2. Install dependencies
```bash
pip install -r requirements.txt
```
> ⚠️ Use `scikit-learn==1.6.1` to match the version the models were trained with.

### 3. Run the app
```bash
streamlit run app.py
```

The dashboard opens at **http://localhost:8501**

---

## Features
- 🔮 Real-time price prediction as you move sliders
- 📊 Feature contribution waterfall chart
- 🔁 Carat sensitivity curve
- 🕸️ Diamond quality radar chart
- 💰 Cut-wise price comparison bar chart
- 📋 Feature values table with scaled contributions
- 🎨 Dark purple gradient theme with glowing UI

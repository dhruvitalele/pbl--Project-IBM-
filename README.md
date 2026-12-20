# 🎓 Student Performance Prediction

An interactive machine learning web app built with **Python**, **scikit-learn**, **Plotly**, and **Streamlit** to clean dirty student records, compare regression models, forecast final grades, and simulate study/attendance changes.

## Project Files
- `app.py` — Complete Streamlit application (cleaning, training, visualization, prediction, batch CSV scoring, and what-if simulator).
- `requirements.txt` — Python dependencies.
- `student_performance_updated_1000.csv` — Dataset placed in the project root.

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```
3. Open the local URL shown in your terminal (usually `http://localhost:8501`).

## Pages Included
1. **Home** — Overview, summary KPI cards, data-cleaning report, and cleaned/raw data preview.
2. **Data Explorer** — Interactive Plotly charts (grade distribution, correlation heatmap, attendance & study trends, ParentalSupport/Gender breakdowns, missing-values summary) plus a static Seaborn heatmap view.
3. **Model Performance** — Comparison of Linear Regression, Random Forest, and Gradient Boosting (R², MAE, RMSE), actual vs predicted scatter plot, feature importance, and downloadable best model (`.joblib`).
4. **Predict** — Single-student prediction form with Pass/Fail badge, At Risk warning (< 70), Plotly gauge, personalized tips, and a **Batch Prediction (Upload CSV)** tab.
5. **What-If Simulator** — Sliders to vary study hours and attendance with real-time sensitivity line charts.

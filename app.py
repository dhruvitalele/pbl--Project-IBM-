"""
Student Performance Prediction - Streamlit Web App
==================================================
A beginner-friendly, end-to-end machine learning web application that cleans
dirty student records, compares three regression models, and provides
interactive predictions, batch scoring, and what-if simulations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


# ---------------------------------------------------------------------------
# App Configuration & Constants
# ---------------------------------------------------------------------------
DATA_FILE = Path(__file__).parent / "student_performance_updated_1000.csv"
MODEL_ARTIFACT_FILE = Path(__file__).parent / "best_student_model.joblib"

TARGET_COL = "FinalGrade"
DROP_COLS = ["StudentID", "Name"]
PASS_THRESHOLD = 70.0
RANDOM_STATE = 42
TEST_SIZE = 0.2

NUMERIC_FEATURES = [
    "AttendanceRate",
    "StudyHoursPerWeek",
    "PreviousGrade",
    "ExtracurricularActivities",
    "Study Hours",
    "Attendance (%)",
]
ORDINAL_FEATURES = ["ParentalSupport"]
GENDER_FEATURES = ["Gender"]
BINARY_FEATURES = ["Online Classes Taken"]
ALL_FEATURES = NUMERIC_FEATURES + ORDINAL_FEATURES + GENDER_FEATURES + BINARY_FEATURES
PARENTAL_SUPPORT_ORDER = ["Low", "Medium", "High"]
REQUIRED_COLUMNS = ALL_FEATURES + [TARGET_COL]

# Consistent color palette used across CSS and charts
PRIMARY_COLOR = "#4F46E5"    # Indigo
SECONDARY_COLOR = "#0EA5E9"  # Sky Blue
SUCCESS_COLOR = "#10B981"    # Emerald (Pass)
WARNING_COLOR = "#F59E0B"    # Amber
DANGER_COLOR = "#EF4444"     # Coral Red (Fail / At Risk)
MUTED_COLOR = "#64748B"      # Slate

PLOTLY_TEMPLATE = "plotly_white"
CHART_COLOR_SEQ = [PRIMARY_COLOR, SECONDARY_COLOR, SUCCESS_COLOR, WARNING_COLOR, "#8B5CF6", DANGER_COLOR]


st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Styling (Modern, Theme-Safe Custom CSS)
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Apply clean, responsive CSS that works well in both light and dark modes."""
    st.markdown(
        f"""
        <style>
        /* Main container spacing */
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }}

        /* Hero banner */
        .hero-card {{
            background: linear-gradient(135deg, {PRIMARY_COLOR} 0%, #3730A3 55%, {SECONDARY_COLOR} 100%);
            color: #FFFFFF;
            padding: 1.9rem 2.2rem;
            border-radius: 18px;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 28px rgba(79, 70, 229, 0.22);
        }}
        .hero-card h1 {{
            color: #FFFFFF;
            margin: 0 0 0.45rem 0;
            font-size: 2.05rem;
            font-weight: 700;
            letter-spacing: -0.02em;
        }}
        .hero-card p {{
            color: rgba(255, 255, 255, 0.9);
            margin: 0;
            font-size: 1.02rem;
            line-height: 1.55;
            max-width: 78ch;
        }}

        /* Metric cards (adaptive border/tint for light & dark themes) */
        .metric-card {{
            background: rgba(79, 70, 229, 0.06);
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-top: 4px solid {PRIMARY_COLOR};
            border-radius: 14px;
            padding: 1.1rem 1.2rem;
            height: 100%;
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }}
        .metric-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
        }}
        .metric-card.sky {{ border-top-color: {SECONDARY_COLOR}; }}
        .metric-card.green {{ border-top-color: {SUCCESS_COLOR}; }}
        .metric-card.amber {{ border-top-color: {WARNING_COLOR}; }}
        .metric-card.red {{ border-top-color: {DANGER_COLOR}; }}

        .metric-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            opacity: 0.75;
            margin-bottom: 0.35rem;
        }}
        .metric-value {{
            font-size: 1.85rem;
            font-weight: 700;
            line-height: 1.15;
            margin-bottom: 0.2rem;
        }}
        .metric-sub {{
            font-size: 0.82rem;
            opacity: 0.7;
        }}

        /* Status & result badges */
        .badge {{
            display: inline-block;
            padding: 0.3rem 0.85rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.86rem;
            letter-spacing: 0.03em;
        }}
        .badge-pass {{
            background: rgba(16, 185, 129, 0.16);
            color: #059669;
            border: 1px solid rgba(16, 185, 129, 0.45);
        }}
        .badge-fail {{
            background: rgba(239, 68, 68, 0.16);
            color: #DC2626;
            border: 1px solid rgba(239, 68, 68, 0.45);
        }}
        .badge-info {{
            background: rgba(79, 70, 229, 0.14);
            color: {PRIMARY_COLOR};
            border: 1px solid rgba(79, 70, 229, 0.38);
        }}
        .badge-warn {{
            background: rgba(245, 158, 11, 0.16);
            color: #B45309;
            border: 1px solid rgba(245, 158, 11, 0.42);
        }}

        /* Result panel & tip items */
        .result-box {{
            background: rgba(14, 165, 233, 0.06);
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 16px;
            padding: 1.35rem 1.5rem;
            margin-bottom: 1rem;
        }}
        .tip-card {{
            background: rgba(148, 163, 184, 0.08);
            border-left: 4px solid {PRIMARY_COLOR};
            border-radius: 10px;
            padding: 0.75rem 1rem;
            margin-bottom: 0.55rem;
            font-size: 0.94rem;
            line-height: 1.45;
        }}
        .tip-card.high {{ border-left-color: {DANGER_COLOR}; }}
        .tip-card.medium {{ border-left-color: {WARNING_COLOR}; }}
        .tip-card.good {{ border-left-color: {SUCCESS_COLOR}; }}

        /* Subtle sidebar title styling */
        .sidebar-brand {{
            background: linear-gradient(135deg, {PRIMARY_COLOR}, {SECONDARY_COLOR});
            color: #FFFFFF;
            padding: 0.9rem 1rem;
            border-radius: 12px;
            margin-bottom: 0.85rem;
        }}
        .sidebar-brand h2 {{
            color: #FFFFFF;
            font-size: 1.12rem;
            margin: 0;
        }}
        .sidebar-brand p {{
            color: rgba(255, 255, 255, 0.86);
            font-size: 0.78rem;
            margin: 0.2rem 0 0 0;
        }}
        .section-title {{
            font-size: 1.18rem;
            font-weight: 700;
            margin: 0.4rem 0 0.7rem 0;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, subtitle: str = "", accent: str = "") -> None:
    """Render a styled KPI card using custom HTML."""
    accent_cls = f" {accent}" if accent else ""
    st.markdown(
        f"""
        <div class="metric-card{accent_cls}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply consistent layout styling across all Plotly charts."""
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=height,
        margin=dict(l=24, r=24, t=48, b=28),
        font=dict(family="Inter, Segoe UI, sans-serif", size=12),
        title=dict(font=dict(size=15)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def show_chart(fig: go.Figure) -> None:
    """Display a Plotly chart full-width in Streamlit."""
    st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# Feature Standardization & Data Cleaning Helpers
# ---------------------------------------------------------------------------
def _parse_online_classes_value(val: Any) -> float:
    """Convert bool/string/numeric Online Classes values into 1.0, 0.0, or NaN."""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (bool, np.bool_)):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float, np.integer, np.floating)):
        if val in (0, 1):
            return float(val)
        return np.nan
    text = str(val).strip().lower()
    if text in {"true", "yes", "y", "1", "1.0"}:
        return 1.0
    if text in {"false", "no", "n", "0", "0.0"}:
        return 0.0
    return np.nan


def _normalize_category(val: Any, valid_values: set[str]) -> Any:
    """Normalize text categories (trim whitespace & title-case); invalid -> NaN."""
    if pd.isna(val):
        return np.nan
    cleaned = str(val).strip().title()
    return cleaned if cleaned in valid_values else np.nan


def standardize_feature_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize feature columns so both training data and new prediction inputs
    (single form, what-if simulator, uploaded batch CSV) go through identical
    cleaning before entering the scikit-learn Pipeline.
    """
    out = df.copy()

    # Ensure every expected model feature exists
    for col in ALL_FEATURES:
        if col not in out.columns:
            out[col] = np.nan

    # Select only model features in a fixed column order
    out = out[ALL_FEATURES].copy()

    # Coerce numeric columns cleanly
    for col in NUMERIC_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # Apply domain validity rules:
    # 1) Clip Attendance (%) to 0-100 and AttendanceRate to 0-100
    out["Attendance (%)"] = out["Attendance (%)"].clip(lower=0, upper=100)
    out["AttendanceRate"] = out["AttendanceRate"].clip(lower=0, upper=100)

    # 2) Replace negative Study Hours (and negative StudyHoursPerWeek) with NaN
    out.loc[out["Study Hours"] < 0, "Study Hours"] = np.nan
    out.loc[out["StudyHoursPerWeek"] < 0, "StudyHoursPerWeek"] = np.nan

    # 3) Normalize categorical & binary columns to plain object/float with np.nan
    #    (avoids Pandas 3 StringDtype/pd.NA issues inside scikit-learn transformers)
    out["Gender"] = (
        out["Gender"]
        .map(lambda v: _normalize_category(v, {"Male", "Female"}))
        .astype(object)
    )
    out["ParentalSupport"] = (
        out["ParentalSupport"]
        .map(lambda v: _normalize_category(v, set(PARENTAL_SUPPORT_ORDER)))
        .astype(object)
    )
    out["Online Classes Taken"] = (
        out["Online Classes Taken"].map(_parse_online_classes_value).astype(float)
    )

    return out


@st.cache_data(show_spinner="Loading and cleaning dataset...")
def load_and_clean_data(csv_path_str: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Load the raw CSV, record dirty-data diagnostics, and return:
    - raw_df: original unmodified dataset (for missing-value reports)
    - model_df: cleaned rows with NaNs preserved in features (so the sklearn
      Pipeline fits median/mode imputers strictly on X_train with zero leakage)
    - display_df: fully imputed, human-readable dataset (for EDA & summaries)
    - report: dictionary summarizing every cleaning step
    """
    csv_path = Path(csv_path_str)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. Please place "
            f"'{DATA_FILE.name}' in the project root folder."
        )

    raw_df = pd.read_csv(csv_path)

    # Verify required columns exist before cleaning
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(
            f"The dataset is missing required columns: {', '.join(missing_cols)}"
        )

    df = raw_df.copy()

    # Count data-quality issues before cleaning
    neg_study_hours = int((pd.to_numeric(df["Study Hours"], errors="coerce") < 0).sum())
    attendance_over_100 = int((pd.to_numeric(df["Attendance (%)"], errors="coerce") > 100).sum())
    dropped_id_cols = [c for c in DROP_COLS if c in df.columns]

    # 1. Drop identifier columns for modeling
    df = df.drop(columns=dropped_id_cols, errors="ignore")

    # 2. Drop exact duplicate rows
    rows_before_dups = len(df)
    df = df.drop_duplicates().copy()
    duplicates_removed = rows_before_dups - len(df)

    # 3. Drop rows with missing FinalGrade (target cannot be fabricated)
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    rows_before_target = len(df)
    df = df.dropna(subset=[TARGET_COL]).copy()
    missing_target_removed = rows_before_target - len(df)

    # 4. Standardize features (clips Attendance (%) 0-100, negative Study Hours -> NaN)
    clean_features = standardize_feature_dataframe(df)
    model_df = clean_features.copy()
    model_df[TARGET_COL] = df[TARGET_COL].values
    model_df = model_df.reset_index(drop=True)

    # 5. Create a fully imputed copy for EDA, tables, and default slider medians
    display_df = model_df.copy()
    for col in NUMERIC_FEATURES:
        median_val = float(display_df[col].median())
        display_df[col] = display_df[col].fillna(median_val)

    for col in ["Gender", "ParentalSupport"]:
        mode_series = display_df[col].mode(dropna=True)
        mode_val = mode_series.iloc[0] if not mode_series.empty else (
            "Medium" if col == "ParentalSupport" else "Male"
        )
        display_df[col] = display_df[col].fillna(mode_val)

    online_mode_series = display_df["Online Classes Taken"].mode(dropna=True)
    online_mode = float(online_mode_series.iloc[0]) if not online_mode_series.empty else 1.0
    display_df["Online Classes Taken"] = display_df["Online Classes Taken"].fillna(online_mode)

    # Encoded numeric helpers for correlation heatmap & display
    display_df["PassFail"] = np.where(display_df[TARGET_COL] >= PASS_THRESHOLD, "Pass", "Fail")
    display_df["Online Classes Label"] = np.where(
        display_df["Online Classes Taken"] == 1.0, "Yes", "No"
    )
    display_df["ParentalSupport_Encoded"] = display_df["ParentalSupport"].map(
        {"Low": 0, "Medium": 1, "High": 2}
    )
    display_df["Gender_Encoded"] = display_df["Gender"].map({"Female": 0, "Male": 1})

    # Missing value summary (from original raw file)
    missing_summary = pd.DataFrame(
        {
            "Column": raw_df.columns,
            "Missing Count": raw_df.isna().sum().values,
            "Missing (%)": (raw_df.isna().mean().values * 100).round(2),
            "Data Type": raw_df.dtypes.astype(str).values,
        }
    ).sort_values("Missing Count", ascending=False).reset_index(drop=True)

    report: dict[str, Any] = {
        "raw_rows": int(len(raw_df)),
        "raw_cols": int(raw_df.shape[1]),
        "clean_rows": int(len(model_df)),
        "feature_count": len(ALL_FEATURES),
        "dropped_id_cols": dropped_id_cols,
        "duplicates_removed": int(duplicates_removed),
        "missing_target_removed": int(missing_target_removed),
        "neg_study_hours_fixed": neg_study_hours,
        "attendance_over_100_clipped": attendance_over_100,
        "total_missing_raw": int(raw_df.isna().sum().sum()),
        "missing_summary": missing_summary,
        "avg_grade": float(display_df[TARGET_COL].mean()),
        "median_grade": float(display_df[TARGET_COL].median()),
        "pass_rate": float((display_df[TARGET_COL] >= PASS_THRESHOLD).mean() * 100),
        "feature_medians": {col: float(display_df[col].median()) for col in NUMERIC_FEATURES},
    }

    return raw_df, model_df, display_df, report


# ---------------------------------------------------------------------------
# Modeling Pipeline (Cached with st.cache_resource)
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """
    Create the scikit-learn ColumnTransformer that performs all imputation,
    scaling, and encoding so training and inference use identical logic.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Ordinal encoding: Low = 0, Medium = 1, High = 2
    # Encoding first turns both missing and unseen values into NaN, which the
    # imputer then fills with the most frequent training category.
    ordinal_pipeline = Pipeline(
        steps=[
            (
                "encoder",
                OrdinalEncoder(
                    categories=[PARENTAL_SUPPORT_ORDER],
                    handle_unknown="use_encoded_value",
                    unknown_value=np.nan,
                ),
            ),
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    # Nominal encoding for Gender (safe against unseen labels)
    gender_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    # Binary column (already mapped to 0.0 / 1.0 / NaN)
    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("ord", ordinal_pipeline, ORDINAL_FEATURES),
            ("gender", gender_pipeline, GENDER_FEATURES),
            ("bin", binary_pipeline, BINARY_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def extract_feature_importance(pipeline: Pipeline) -> pd.DataFrame:
    """
    Return a sorted DataFrame of feature importances for both tree models
    (feature_importances_) and linear models (|standardized coefficient|).
    """
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    try:
        raw_names = list(preprocessor.get_feature_names_out())
    except Exception:
        raw_names = [f"Feature {i}" for i in range(model.n_features_in_)]

    # Make encoded names friendlier for charts
    friendly_map = {
        "AttendanceRate": "Attendance Rate",
        "StudyHoursPerWeek": "Study Hours / Week",
        "PreviousGrade": "Previous Grade",
        "ExtracurricularActivities": "Extracurricular Activities",
        "Study Hours": "Daily Study Hours",
        "Attendance (%)": "Attendance (%)",
        "ParentalSupport": "Parental Support (0-2)",
        "Online Classes Taken": "Online Classes (0/1)",
        "Gender_Female": "Gender: Female",
        "Gender_Male": "Gender: Male",
    }
    labels = [friendly_map.get(name, name) for name in raw_names]

    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
        metric_name = "Importance"
    elif hasattr(model, "coef_"):
        coefs = np.asarray(model.coef_, dtype=float).ravel()
        total = np.sum(np.abs(coefs))
        values = np.abs(coefs) / total if total > 0 else np.abs(coefs)
        metric_name = "Normalized |Coef|"
    else:
        values = np.zeros(len(labels))
        metric_name = "Importance"

    imp_df = pd.DataFrame({"Feature": labels, metric_name: values})
    return imp_df.sort_values(metric_name, ascending=True).reset_index(drop=True)


@st.cache_resource(show_spinner="Training regression models...")
def train_models(_model_df: pd.DataFrame, data_signature: tuple[int, float]) -> dict[str, Any]:
    """
    Train Linear Regression, Random Forest, and Gradient Boosting on an 80/20
    split (random_state=42), evaluate them, and automatically select the best.
    Note: `_model_df` has a leading underscore so Streamlit caches by `data_signature`.
    """
    X = _model_df[ALL_FEATURES].copy()
    y = _model_df[TARGET_COL].astype(float).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    candidate_models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=4,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
        ),
    }

    trained_pipelines: dict[str, Pipeline] = {}
    predictions: dict[str, np.ndarray] = {}
    feature_importances: dict[str, pd.DataFrame] = {}
    results_rows: list[dict[str, Any]] = []

    for name, estimator in candidate_models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        r2 = float(r2_score(y_test, y_pred))
        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(root_mean_squared_error(y_test, y_pred))

        # Classification-style Pass/Fail accuracy on threshold 70 (for context)
        pass_actual = (y_test >= PASS_THRESHOLD).astype(int)
        pass_pred = (y_pred >= PASS_THRESHOLD).astype(int)
        pass_acc = float((pass_actual == pass_pred).mean() * 100)

        trained_pipelines[name] = pipe
        predictions[name] = y_pred
        feature_importances[name] = extract_feature_importance(pipe)
        results_rows.append(
            {
                "Model": name,
                "R2": r2,
                "MAE": mae,
                "RMSE": rmse,
                "Pass/Fail Acc (%)": pass_acc,
            }
        )

    metrics_df = (
        pd.DataFrame(results_rows)
        .sort_values(by=["R2", "RMSE"], ascending=[False, True])
        .reset_index(drop=True)
    )
    best_model_name = str(metrics_df.iloc[0]["Model"])
    best_pipeline = trained_pipelines[best_model_name]

    # Save best pipeline with joblib so it can be reused outside Streamlit
    saved_artifact = False
    try:
        joblib.dump(best_pipeline, MODEL_ARTIFACT_FILE)
        saved_artifact = True
    except OSError:
        saved_artifact = False

    return {
        "pipelines": trained_pipelines,
        "predictions": predictions,
        "feature_importances": feature_importances,
        "metrics_df": metrics_df,
        "best_model_name": best_model_name,
        "best_pipeline": best_pipeline,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "saved_artifact": saved_artifact,
    }


def predict_grade(pipeline: Pipeline, input_df: pd.DataFrame) -> np.ndarray:
    """Standardize raw input rows, run the fitted pipeline, and clip to 0-100."""
    clean_input = standardize_feature_dataframe(input_df)
    preds = pipeline.predict(clean_input)
    return np.clip(preds, 0.0, 100.0)


def generate_improvement_tips(student: dict[str, Any], pred_grade: float) -> list[tuple[str, str]]:
    """Return personalized (severity, message) improvement tips based on inputs."""
    tips: list[tuple[str, str]] = []

    att_rate = float(student["AttendanceRate"])
    att_pct = float(student["Attendance (%)"])
    weekly_hrs = float(student["StudyHoursPerWeek"])
    daily_hrs = float(student["Study Hours"])
    prev_grade = float(student["PreviousGrade"])
    extra = int(student["ExtracurricularActivities"])
    support = str(student["ParentalSupport"])
    online = bool(student["Online Classes Taken"])

    if pred_grade < PASS_THRESHOLD:
        tips.append(
            (
                "high",
                f"Priority Alert: Your projected grade ({pred_grade:.1f}) is below the "
                f"{PASS_THRESHOLD:.0f} pass mark. Consider scheduling a check-in with an "
                f"instructor or peer tutor this week.",
            )
        )

    if att_rate < 80 or att_pct < 70:
        tips.append(
            (
                "high",
                "Boost Attendance: Aim to keep attendance consistently above 85–90%. "
                "Attending live sessions ensures you catch key examples and exam hints.",
            )
        )
    elif att_rate < 90:
        tips.append(
            (
                "medium",
                "Stay Consistent in Class: You have solid attendance, and pushing past 90% "
                "can help close minor concept gaps.",
            )
        )

    if weekly_hrs < 12 or daily_hrs < 1.5:
        tips.append(
            (
                "high",
                "Increase Focused Study Time: Try adding 4–6 extra hours per week using "
                "short, distraction-free blocks (e.g., 45 min study + 10 min break).",
            )
        )
    elif weekly_hrs < 18:
        tips.append(
            (
                "medium",
                "Sharpen Study Routine: Mix passive rereading with active recall "
                "(flashcards and timed practice questions) to get more from each hour.",
            )
        )

    if prev_grade < 72:
        tips.append(
            (
                "high",
                "Strengthen Core Fundamentals: Review weaker topics from previous assessments "
                "before moving on to advanced chapters.",
            )
        )

    if support == "Low":
        tips.append(
            (
                "medium",
                "Build a Support Circle: Pair up with a study group, academic mentor, or "
                "campus learning center for regular accountability and encouragement.",
            )
        )

    if not online:
        tips.append(
            (
                "medium",
                "Use Supplemental Online Resources: Recorded lectures or short topic quizzes "
                "can reinforce tricky material at your own pace.",
            )
        )

    if extra == 0:
        tips.append(
            (
                "good",
                "Balance Academics with Activities: Joining one structured club or study "
                "society can improve motivation, time management, and well-being.",
            )
        )
    elif extra >= 3 and pred_grade < 78:
        tips.append(
            (
                "medium",
                "Watch Your Schedule Load: Participating in 3+ extracurriculars is great, "
                "just ensure peak exam weeks keep enough time reserved for revision.",
            )
        )

    if not tips or (pred_grade >= 85 and all(lvl == "good" for lvl, _ in tips)):
        tips.append(
            (
                "good",
                "Strong Momentum: Keep up your current attendance and study rhythm. "
                "Teaching concepts to classmates is a great way to lock in top marks.",
            )
        )

    return tips


def make_gauge_chart(value: float, title: str = "Predicted Final Grade") -> go.Figure:
    """Create a polished Plotly gauge chart with the 70-point Pass threshold."""
    bar_color = SUCCESS_COLOR if value >= PASS_THRESHOLD else DANGER_COLOR
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=value,
            delta={
                "reference": PASS_THRESHOLD,
                "increasing": {"color": SUCCESS_COLOR},
                "decreasing": {"color": DANGER_COLOR},
                "valueformat": ".1f",
                "suffix": " vs Pass (70)",
            },
            number={"suffix": " / 100", "font": {"size": 30}},
            title={"text": title, "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": bar_color, "thickness": 0.28},
                "steps": [
                    {"range": [0, 60], "color": "rgba(239, 68, 68, 0.16)"},
                    {"range": [60, PASS_THRESHOLD], "color": "rgba(245, 158, 11, 0.22)"},
                    {"range": [PASS_THRESHOLD, 85], "color": "rgba(14, 165, 233, 0.16)"},
                    {"range": [85, 100], "color": "rgba(16, 185, 129, 0.20)"},
                ],
                "threshold": {
                    "line": {"color": "#0F172A", "width": 3},
                    "thickness": 0.8,
                    "value": PASS_THRESHOLD,
                },
            },
        )
    )
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=55, b=15))
    return fig


# ---------------------------------------------------------------------------
# Page Renderers
# ---------------------------------------------------------------------------
def render_home_page(
    raw_df: pd.DataFrame,
    display_df: pd.DataFrame,
    report: dict[str, Any],
    bundle: dict[str, Any],
) -> None:
    """Page 1: Project overview, KPI summary cards, cleaning report, and preview."""
    st.markdown(
        """
        <div class="hero-card">
            <h1>🎓 Student Performance Prediction</h1>
            <p>
                An interactive machine learning dashboard that cleans noisy student records,
                compares three regression models, forecasts final grades, and lets you test
                how attendance and study habits affect student outcomes.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card(
            "Clean Records",
            f"{report['clean_rows']:,}",
            f"From {report['raw_rows']:,} raw rows",
            accent="",
        )
    with c2:
        render_metric_card(
            "Model Features",
            f"{report['feature_count']}",
            "6 numeric · 3 categorical/binary",
            accent="sky",
        )
    with c3:
        render_metric_card(
            "Average Final Grade",
            f"{report['avg_grade']:.1f}",
            f"Median: {report['median_grade']:.1f} / 100",
            accent="amber",
        )
    with c4:
        render_metric_card(
            f"Pass Rate (≥ {PASS_THRESHOLD:.0f})",
            f"{report['pass_rate']:.1f}%",
            f"Best model: {bundle['best_model_name']}",
            accent="green",
        )

    st.write("")
    left, right = st.columns([1.45, 1])
    with left:
        st.markdown('<div class="section-title">What You Can Do Here</div>', unsafe_allow_html=True)
        st.markdown(
            """
            - **Data Explorer:** Inspect grade distributions, correlations, attendance/study trends, and raw missing values.
            - **Model Performance:** Compare Linear Regression, Random Forest, and Gradient Boosting using R², MAE, and RMSE.
            - **Predict:** Enter a single student profile—or upload a CSV for **Batch Prediction**—to get grades, Pass/Fail status, and personalized tips.
            - **What-If Simulator:** Move study hours and attendance sliders to visualize how predicted grades shift in real time.
            """
        )
    with right:
        st.markdown('<div class="section-title">Quick Model Snapshot</div>', unsafe_allow_html=True)
        best_row = bundle["metrics_df"].iloc[0]
        st.info(
            f"**Auto-Selected Best Model:** `{bundle['best_model_name']}`\n\n"
            f"- **R²:** `{best_row['R2']:.4f}`\n"
            f"- **MAE:** `{best_row['MAE']:.2f}` grade points\n"
            f"- **RMSE:** `{best_row['RMSE']:.2f}` grade points"
        )

    with st.expander("🧹 Data Cleaning Summary (Applied Automatically)", expanded=False):
        cc1, cc2, cc3, cc4 = st.columns(4)
        cc1.metric("Duplicates Removed", report["duplicates_removed"])
        cc2.metric("Missing Target Rows Dropped", report["missing_target_removed"])
        cc3.metric("Negative 'Study Hours' Fixed", report["neg_study_hours_fixed"])
        cc4.metric("'Attendance (%)' > 100 Clipped", report["attendance_over_100_clipped"])
        st.caption(
            f"Dropped identifier columns for modeling: `{', '.join(report['dropped_id_cols']) or 'None'}`. "
            f"Remaining missing numeric values are imputed with **median** and categoricals with **mode** "
            f"inside the scikit-learn `ColumnTransformer` (fitted on the training split to prevent data leakage)."
        )

    st.markdown('<div class="section-title">Dataset Preview</div>', unsafe_allow_html=True)
    tab_clean, tab_raw = st.tabs(["Cleaned Data (Ready for Analysis)", "Raw CSV (Before Cleaning)"])
    with tab_clean:
        preview_cols = ALL_FEATURES + [TARGET_COL, "PassFail"]
        st.dataframe(display_df[preview_cols].head(25), width="stretch", hide_index=True)
    with tab_raw:
        st.dataframe(raw_df.head(25), width="stretch", hide_index=True)


def render_data_explorer_page(display_df: pd.DataFrame, report: dict[str, Any]) -> None:
    """Page 2: Interactive Plotly EDA visualizations and missing-value audit."""
    st.title("📊 Data Explorer")
    st.caption(
        "Explore grade distributions, relationships between study habits and performance, "
        "and the missing-value profile of the raw dataset."
    )

    tab_dist, tab_rel, tab_groups, tab_missing = st.tabs(
        [
            "Distribution & Correlations",
            "Attendance & Study Trends",
            "Parental Support & Gender",
            "Missing Values Summary",
        ]
    )

    # --- Tab 1: FinalGrade distribution + Correlation heatmap ---
    with tab_dist:
        c1, c2 = st.columns(2)
        with c1:
            fig_hist = px.histogram(
                display_df,
                x=TARGET_COL,
                nbins=18,
                color="PassFail",
                color_discrete_map={"Pass": SUCCESS_COLOR, "Fail": DANGER_COLOR},
                title="FinalGrade Distribution (Pass ≥ 70)",
                labels={TARGET_COL: "Final Grade", "count": "Number of Students"},
            )
            fig_hist.add_vline(
                x=PASS_THRESHOLD,
                line_dash="dash",
                line_color="#0F172A",
                annotation_text="Pass (70)",
                annotation_position="top right",
            )
            show_chart(style_plotly(fig_hist, height=390))

        with c2:
            corr_cols = [
                "AttendanceRate",
                "StudyHoursPerWeek",
                "PreviousGrade",
                "ExtracurricularActivities",
                "Study Hours",
                "Attendance (%)",
                "ParentalSupport_Encoded",
                "Gender_Encoded",
                "Online Classes Taken",
                TARGET_COL,
            ]
            corr_labels = {
                "AttendanceRate": "Att. Rate",
                "StudyHoursPerWeek": "Study Hrs/Wk",
                "PreviousGrade": "Prev. Grade",
                "ExtracurricularActivities": "Extracurr.",
                "Study Hours": "Daily Study",
                "Attendance (%)": "Att. (%)",
                "ParentalSupport_Encoded": "Parent Supp.",
                "Gender_Encoded": "Gender (M=1)",
                "Online Classes Taken": "Online Class",
                TARGET_COL: "FinalGrade",
            }
            corr_matrix = display_df[corr_cols].corr().rename(index=corr_labels, columns=corr_labels)

            fig_corr = px.imshow(
                corr_matrix.round(2),
                text_auto=True,
                aspect="auto",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Feature Correlation Heatmap",
            )
            show_chart(style_plotly(fig_corr, height=390))

        with st.expander("View Static Seaborn Correlation Heatmap"):
            fig_mpl, ax = plt.subplots(figsize=(8.5, 5.2))
            sns.heatmap(
                corr_matrix,
                annot=True,
                fmt=".2f",
                cmap="coolwarm",
                vmin=-1,
                vmax=1,
                linewidths=0.5,
                ax=ax,
            )
            ax.set_title("Correlation Matrix (Seaborn View)", fontsize=12, fontweight="bold")
            fig_mpl.tight_layout()
            st.pyplot(fig_mpl)
            plt.close(fig_mpl)

    # --- Tab 2: Grade vs Attendance & Study Hours ---
    with tab_rel:
        c1, c2 = st.columns(2)
        with c1:
            att_choice = st.radio(
                "Select attendance column:",
                ["AttendanceRate", "Attendance (%)"],
                horizontal=True,
                key="eda_att_choice",
            )
            fig_att = px.scatter(
                display_df,
                x=att_choice,
                y=TARGET_COL,
                color="PassFail",
                color_discrete_map={"Pass": SUCCESS_COLOR, "Fail": DANGER_COLOR},
                opacity=0.68,
                hover_data=["PreviousGrade", "ParentalSupport", "Gender"],
                title=f"FinalGrade vs {att_choice}",
            )
            show_chart(style_plotly(fig_att, height=400))

        with c2:
            study_choice = st.radio(
                "Select study hours column:",
                ["StudyHoursPerWeek", "Study Hours"],
                horizontal=True,
                key="eda_study_choice",
            )
            fig_study = px.scatter(
                display_df,
                x=study_choice,
                y=TARGET_COL,
                color="PassFail",
                color_discrete_map={"Pass": SUCCESS_COLOR, "Fail": DANGER_COLOR},
                opacity=0.68,
                hover_data=["PreviousGrade", "ParentalSupport", "Gender"],
                title=f"FinalGrade vs {study_choice}",
            )
            show_chart(style_plotly(fig_study, height=400))

        # Binned average summary line chart makes weak/noisy patterns easier to read
        st.markdown('<div class="section-title">Average FinalGrade Across Study & Attendance Bands</div>', unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        with b1:
            tmp_att = display_df.copy()
            tmp_att["Attendance Band"] = pd.cut(
                tmp_att["AttendanceRate"], bins=[0, 75, 82, 88, 92, 100], include_lowest=True
            ).astype(str)
            grp_att = tmp_att.groupby("Attendance Band", as_index=False)[TARGET_COL].mean()
            fig_att_bar = px.bar(
                grp_att,
                x="Attendance Band",
                y=TARGET_COL,
                text_auto=".1f",
                color_discrete_sequence=[SECONDARY_COLOR],
                title="Mean Grade by AttendanceRate Band",
            )
            fig_att_bar.update_yaxes(range=[60, 95])
            show_chart(style_plotly(fig_att_bar, height=330))

        with b2:
            tmp_std = display_df.copy()
            tmp_std["Study Band"] = pd.cut(
                tmp_std["StudyHoursPerWeek"], bins=[0, 12, 18, 24, 30], include_lowest=True
            ).astype(str)
            grp_std = tmp_std.groupby("Study Band", as_index=False)[TARGET_COL].mean()
            fig_std_bar = px.bar(
                grp_std,
                x="Study Band",
                y=TARGET_COL,
                text_auto=".1f",
                color_discrete_sequence=[PRIMARY_COLOR],
                title="Mean Grade by Weekly Study Hours Band",
            )
            fig_std_bar.update_yaxes(range=[60, 95])
            show_chart(style_plotly(fig_std_bar, height=330))

    # --- Tab 3: Grade by ParentalSupport & Gender ---
    with tab_groups:
        c1, c2 = st.columns(2)
        with c1:
            fig_ps = px.box(
                display_df,
                x="ParentalSupport",
                y=TARGET_COL,
                color="ParentalSupport",
                category_orders={"ParentalSupport": PARENTAL_SUPPORT_ORDER},
                color_discrete_sequence=[WARNING_COLOR, SECONDARY_COLOR, SUCCESS_COLOR],
                points="outliers",
                title="FinalGrade by Parental Support",
            )
            fig_ps.update_layout(showlegend=False)
            show_chart(style_plotly(fig_ps, height=390))

        with c2:
            fig_gen = px.violin(
                display_df,
                x="Gender",
                y=TARGET_COL,
                color="Gender",
                box=True,
                points="outliers",
                color_discrete_sequence=[PRIMARY_COLOR, SECONDARY_COLOR],
                title="FinalGrade by Gender",
            )
            fig_gen.update_layout(showlegend=False)
            show_chart(style_plotly(fig_gen, height=390))

        st.markdown('<div class="section-title">Group Summary Table</div>', unsafe_allow_html=True)
        group_summary = (
            display_df.groupby(["ParentalSupport", "Gender"], as_index=False)
            .agg(
                Students=(TARGET_COL, "count"),
                Avg_Grade=(TARGET_COL, "mean"),
                Median_Grade=(TARGET_COL, "median"),
                Pass_Rate=(TARGET_COL, lambda s: (s >= PASS_THRESHOLD).mean() * 100),
            )
            .sort_values("Avg_Grade", ascending=False)
        )
        group_summary["Avg_Grade"] = group_summary["Avg_Grade"].round(2)
        group_summary["Median_Grade"] = group_summary["Median_Grade"].round(2)
        group_summary["Pass_Rate"] = group_summary["Pass_Rate"].round(1)
        st.dataframe(group_summary, width="stretch", hide_index=True)

    # --- Tab 4: Missing Values Summary ---
    with tab_missing:
        missing_df = report["missing_summary"]
        c1, c2 = st.columns([1.3, 1])
        with c1:
            fig_miss = px.bar(
                missing_df.sort_values("Missing (%)", ascending=True),
                x="Missing (%)",
                y="Column",
                orientation="h",
                text_auto=".1f",
                color="Missing (%)",
                color_continuous_scale="Oranges",
                title="Missing Values per Column (Raw Dataset)",
            )
            fig_miss.update_layout(coloraxis_showscale=False)
            show_chart(style_plotly(fig_miss, height=420))
        with c2:
            st.markdown('<div class="section-title">Missing Values Table</div>', unsafe_allow_html=True)
            st.dataframe(missing_df, width="stretch", hide_index=True)
            st.caption(
                f"Total missing cells in raw file: **{report['total_missing_raw']}**. "
                f"Additionally fixed **{report['neg_study_hours_fixed']}** negative `Study Hours` values "
                f"and clipped **{report['attendance_over_100_clipped']}** `Attendance (%)` values above 100."
            )


def render_model_performance_page(bundle: dict[str, Any]) -> None:
    """Page 3: Model comparison metrics, scatter plot, and feature importances."""
    st.title("📈 Model Performance")
    st.caption(
        f"Evaluating 3 regression models on an 80/20 train-test split "
        f"({len(bundle['X_train'])} train / {len(bundle['X_test'])} test rows, `random_state={RANDOM_STATE}`)."
    )

    metrics_df: pd.DataFrame = bundle["metrics_df"]
    best_name: str = bundle["best_model_name"]
    best_row = metrics_df.iloc[0]

    # Top KPI cards for the winning model
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Auto-Selected Best", best_name, "Highest R² / lowest RMSE", accent="green")
    with c2:
        render_metric_card("Test R² Score", f"{best_row['R2']:.4f}", "1.0 is perfect fit", accent="")
    with c3:
        render_metric_card("Test MAE", f"{best_row['MAE']:.2f}", "Avg absolute error (pts)", accent="sky")
    with c4:
        render_metric_card("Test RMSE", f"{best_row['RMSE']:.2f}", "Root mean squared error", accent="amber")

    # Helpful, honest note when dataset signal is weak
    if float(best_row["R2"]) < 0.1:
        st.warning(
            "**Data Insight:** All three models have low or near-zero R² on this dataset. "
            "That is expected because the feature correlations with `FinalGrade` in "
            "`student_performance_updated_1000.csv` are very weak (roughly −0.03 to +0.04). "
            "With noisy/weakly correlated inputs, regression models naturally predict close to the "
            "mean grade (~80) to minimize squared error. The app still demonstrates the complete "
            "production ML pipeline end to end!"
        )

    st.markdown('<div class="section-title">Model Comparison Table</div>', unsafe_allow_html=True)
    display_metrics = metrics_df.copy()
    display_metrics["Status"] = np.where(display_metrics["Model"] == best_name, "🏆 Best", "Candidate")
    st.dataframe(
        display_metrics.style.format(
            {"R2": "{:.4f}", "MAE": "{:.3f}", "RMSE": "{:.3f}", "Pass/Fail Acc (%)": "{:.1f}%"}
        ),
        width="stretch",
        hide_index=True,
    )

    # Bar chart comparison
    tab_err, tab_r2 = st.tabs(["MAE & RMSE (Lower is Better)", "R² Score (Higher is Better)"])
    with tab_err:
        err_long = metrics_df.melt(
            id_vars="Model", value_vars=["MAE", "RMSE"], var_name="Metric", value_name="Score"
        )
        fig_err = px.bar(
            err_long,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            text_auto=".2f",
            color_discrete_sequence=[SECONDARY_COLOR, PRIMARY_COLOR],
            title="Error Comparison: MAE vs RMSE",
        )
        show_chart(style_plotly(fig_err, height=340))
    with tab_r2:
        fig_r2 = px.bar(
            metrics_df,
            x="Model",
            y="R2",
            text_auto=".4f",
            color="Model",
            color_discrete_sequence=CHART_COLOR_SEQ,
            title="R² Score Comparison Across Models",
        )
        fig_r2.add_hline(y=0, line_dash="dash", line_color=MUTED_COLOR)
        fig_r2.update_layout(showlegend=False)
        show_chart(style_plotly(fig_r2, height=340))

    # Inspect any model in detail
    st.markdown('<div class="section-title">Detailed Diagnostics</div>', unsafe_allow_html=True)
    selected_model = st.selectbox(
        "Choose a model to inspect:",
        options=list(bundle["pipelines"].keys()),
        index=list(bundle["pipelines"].keys()).index(best_name),
    )

    y_test = np.asarray(bundle["y_test"], dtype=float)
    y_pred = np.asarray(bundle["predictions"][selected_model], dtype=float)
    residuals = y_test - y_pred

    c_left, c_right = st.columns(2)
    with c_left:
        scatter_df = pd.DataFrame(
            {
                "Actual": y_test,
                "Predicted": y_pred,
                "Residual": residuals,
                "Status": np.where(y_test >= PASS_THRESHOLD, "Actual Pass", "Actual Fail"),
            }
        )
        min_val = float(min(y_test.min(), y_pred.min())) - 2
        max_val = float(max(y_test.max(), y_pred.max())) + 2
        fig_scat = px.scatter(
            scatter_df,
            x="Actual",
            y="Predicted",
            color="Status",
            color_discrete_map={"Actual Pass": SUCCESS_COLOR, "Actual Fail": DANGER_COLOR},
            opacity=0.72,
            hover_data={"Residual": ":.2f"},
            title=f"Actual vs Predicted FinalGrade — {selected_model}",
        )
        fig_scat.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode="lines",
                name="Ideal Fit (y = x)",
                line=dict(color="#0F172A", dash="dash", width=2),
            )
        )
        show_chart(style_plotly(fig_scat, height=400))

    with c_right:
        imp_df = bundle["feature_importances"][selected_model]
        imp_col = imp_df.columns[1]
        fig_imp = px.bar(
            imp_df,
            x=imp_col,
            y="Feature",
            orientation="h",
            text_auto=".3f",
            color=imp_col,
            color_continuous_scale="Indigo" if "Indigo" in px.colors.named_colorscales() else "Blues",
            title=f"Feature Importance — {selected_model}",
        )
        fig_imp.update_layout(coloraxis_showscale=False)
        show_chart(style_plotly(fig_imp, height=400))

    with st.expander("View Residual Distribution & Saved Model Artifact"):
        fig_res = px.histogram(
            x=residuals,
            nbins=20,
            color_discrete_sequence=[PRIMARY_COLOR],
            title=f"Residual Errors (Actual − Predicted) — {selected_model}",
            labels={"x": "Residual (Grade Points)", "count": "Count"},
        )
        fig_res.add_vline(x=0, line_dash="dash", line_color=DANGER_COLOR)
        show_chart(style_plotly(fig_res, height=300))

        if bundle["saved_artifact"]:
            st.success(
                f"Best pipeline (`{best_name}`) saved via `joblib` to `{MODEL_ARTIFACT_FILE.name}`."
            )
            try:
                model_bytes = MODEL_ARTIFACT_FILE.read_bytes()
                st.download_button(
                    label="⬇️ Download Best Model (.joblib)",
                    data=model_bytes,
                    file_name=MODEL_ARTIFACT_FILE.name,
                    mime="application/octet-stream",
                )
            except OSError:
                pass


def render_predict_page(bundle: dict[str, Any], report: dict[str, Any]) -> None:
    """Page 4: Single student prediction form + optional Batch CSV Prediction tab."""
    st.title("🎯 Predict Final Grade")
    st.caption(
        f"Using the auto-selected best model: **{bundle['best_model_name']}**. "
        f"Students predicted below **{PASS_THRESHOLD:.0f}** are flagged as **At Risk**."
    )

    tab_single, tab_batch = st.tabs(["Single Student Prediction", "Batch Prediction (Upload CSV)"])
    medians = report["feature_medians"]

    # --- Tab 1: Single Prediction Form ---
    with tab_single:
        with st.form("student_predict_form"):
            st.markdown('<div class="section-title">Student Profile</div>', unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            with col1:
                gender = st.selectbox("Gender", options=["Male", "Female"])
                attendance_rate = st.slider(
                    "Attendance Rate (%)",
                    min_value=50,
                    max_value=100,
                    value=int(round(medians["AttendanceRate"])),
                    step=1,
                )
                study_hours_week = st.slider(
                    "Study Hours Per Week",
                    min_value=0,
                    max_value=45,
                    value=int(round(medians["StudyHoursPerWeek"])),
                    step=1,
                )
                previous_grade = st.slider(
                    "Previous Grade",
                    min_value=0,
                    max_value=100,
                    value=int(round(medians["PreviousGrade"])),
                    step=1,
                )
            with col2:
                extracurricular = st.selectbox(
                    "Extracurricular Activities (count)",
                    options=[0, 1, 2, 3],
                    index=1,
                )
                parental_support = st.selectbox(
                    "Parental Support",
                    options=PARENTAL_SUPPORT_ORDER,
                    index=1,
                )
                online_classes = st.radio(
                    "Online Classes Taken",
                    options=["Yes", "No"],
                    horizontal=True,
                )

                with st.expander("Additional Dataset Columns (optional)"):
                    daily_study_hours = st.number_input(
                        "Daily Study Hours (`Study Hours`)",
                        min_value=0.0,
                        max_value=12.0,
                        value=float(round(medians["Study Hours"], 1)),
                        step=0.1,
                    )
                    attendance_pct = st.slider(
                        "Attendance (%) — secondary column",
                        min_value=0,
                        max_value=100,
                        value=int(round(medians["Attendance (%)"])),
                        step=1,
                    )

            submitted = st.form_submit_button(
                "🔮 Predict Final Grade", type="primary", width="stretch"
            )

        if submitted:
            try:
                student_input = {
                    "AttendanceRate": attendance_rate,
                    "StudyHoursPerWeek": study_hours_week,
                    "PreviousGrade": previous_grade,
                    "ExtracurricularActivities": extracurricular,
                    "Study Hours": daily_study_hours,
                    "Attendance (%)": attendance_pct,
                    "ParentalSupport": parental_support,
                    "Gender": gender,
                    "Online Classes Taken": True if online_classes == "Yes" else False,
                }
                input_df = pd.DataFrame([student_input])
                pred_grade = float(predict_grade(bundle["best_pipeline"], input_df)[0])
                passed = pred_grade >= PASS_THRESHOLD

                # Also compute all 3 model predictions for comparison
                all_preds = {
                    m_name: float(predict_grade(m_pipe, input_df)[0])
                    for m_name, m_pipe in bundle["pipelines"].items()
                }

                st.session_state["last_prediction"] = {
                    "student": student_input,
                    "pred_grade": pred_grade,
                    "passed": passed,
                    "all_preds": all_preds,
                }
            except Exception as exc:
                st.error(f"Could not generate prediction: {exc}")

        # Display latest prediction result cleanly
        if "last_prediction" in st.session_state:
            res = st.session_state["last_prediction"]
            pred_grade = res["pred_grade"]
            passed = res["passed"]

            st.divider()
            if not passed:
                st.error(
                    f"⚠️ **At Risk Warning:** The predicted grade (**{pred_grade:.1f}**) is below "
                    f"the Pass threshold of **{PASS_THRESHOLD:.0f}**. Early intervention is recommended."
                )

            r_left, r_right = st.columns([1.15, 1])
            with r_left:
                badge_html = (
                    '<span class="badge badge-pass">✓ PASS</span>'
                    if passed
                    else '<span class="badge badge-fail">✗ FAIL · AT RISK</span>'
                )
                st.markdown(
                    f"""
                    <div class="result-box">
                        <div class="metric-label">Predicted Final Grade</div>
                        <div style="display:flex; align-items:center; gap:1rem; flex-wrap:wrap;">
                            <span style="font-size:2.8rem; font-weight:800; line-height:1;">
                                {pred_grade:.1f}
                            </span>
                            {badge_html}
                        </div>
                        <div style="margin-top:0.55rem; opacity:0.75; font-size:0.9rem;">
                            Model: <strong>{bundle['best_model_name']}</strong> ·
                            Margin vs Pass (70): <strong>{pred_grade - PASS_THRESHOLD:+.1f} pts</strong>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown('<div class="section-title">All Models Agreement</div>', unsafe_allow_html=True)
                agree_cols = st.columns(3)
                for col_box, (m_name, m_val) in zip(agree_cols, res["all_preds"].items()):
                    with col_box:
                        st.metric(
                            label=m_name,
                            value=f"{m_val:.1f}",
                            delta=f"{m_val - PASS_THRESHOLD:+.1f} vs 70",
                        )

            with r_right:
                show_chart(make_gauge_chart(pred_grade, "Predicted Grade Gauge"))

            # Personalized improvement tips
            st.markdown('<div class="section-title">Personalized Improvement Tips</div>', unsafe_allow_html=True)
            tips = generate_improvement_tips(res["student"], pred_grade)
            for severity, tip_text in tips:
                st.markdown(
                    f'<div class="tip-card {severity}">{tip_text}</div>',
                    unsafe_allow_html=True,
                )

    # --- Tab 2: Batch CSV Prediction ---
    with tab_batch:
        st.markdown(
            "Upload a CSV file containing student records to predict `FinalGrade` and "
            "`Pass/Fail` status for all rows at once. Missing values and dirty entries "
            "(negative `Study Hours`, `Attendance (%) > 100`) are cleaned automatically."
        )

        # Provide a downloadable template CSV
        sample_df = pd.DataFrame(
            [
                {
                    "StudentID": 1001,
                    "Name": "Aarav Patel",
                    "Gender": "Male",
                    "AttendanceRate": 91,
                    "StudyHoursPerWeek": 22,
                    "PreviousGrade": 84,
                    "ExtracurricularActivities": 2,
                    "ParentalSupport": "High",
                    "Study Hours": 3.5,
                    "Attendance (%)": 89,
                    "Online Classes Taken": True,
                },
                {
                    "StudentID": 1002,
                    "Name": "Maya Nair",
                    "Gender": "Female",
                    "AttendanceRate": 74,
                    "StudyHoursPerWeek": 9,
                    "PreviousGrade": 65,
                    "ExtracurricularActivities": 0,
                    "ParentalSupport": "Low",
                    "Study Hours": 1.2,
                    "Attendance (%)": 64,
                    "Online Classes Taken": False,
                },
            ]
        )
        st.download_button(
            label="📄 Download Sample Input CSV Template",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="batch_prediction_template.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Upload student CSV file", type=["csv"])
        if uploaded is not None:
            try:
                batch_raw = pd.read_csv(uploaded)
                if batch_raw.empty:
                    st.warning("The uploaded CSV file is empty. Please upload a file with at least one row.")
                else:
                    missing_expected = [c for c in ALL_FEATURES if c not in batch_raw.columns]
                    if missing_expected:
                        st.warning(
                            f"These columns were missing and imputed using training defaults: "
                            f"`{', '.join(missing_expected)}`"
                        )

                    batch_preds = predict_grade(bundle["best_pipeline"], batch_raw)
                    results_df = batch_raw.copy()
                    results_df["Predicted_FinalGrade"] = np.round(batch_preds, 2)
                    results_df["Predicted_Status"] = np.where(
                        batch_preds >= PASS_THRESHOLD, "Pass", "Fail (At Risk)"
                    )

                    n_total = len(results_df)
                    n_pass = int((batch_preds >= PASS_THRESHOLD).sum())
                    n_risk = n_total - n_pass

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Rows Predicted", n_total)
                    m2.metric("Avg Predicted Grade", f"{batch_preds.mean():.1f}")
                    m3.metric("Predicted Pass", n_pass)
                    m4.metric("At Risk (< 70)", n_risk)

                    st.dataframe(results_df, width="stretch", hide_index=True)

                    st.download_button(
                        label="⬇️ Download Predictions CSV",
                        data=results_df.to_csv(index=False).encode("utf-8"),
                        file_name="student_grade_predictions.csv",
                        mime="text/csv",
                        type="primary",
                    )
            except Exception as exc:
                st.error(f"Could not process the uploaded CSV file: {exc}")


def render_what_if_page(bundle: dict[str, Any], report: dict[str, Any]) -> None:
    """Page 5: Interactive What-If Simulator with live sensitivity line charts."""
    st.title("🧪 What-If Simulator")
    st.caption(
        "Adjust study hours and attendance sliders to explore how the selected model's "
        "predicted grade responds relative to a baseline student profile."
    )

    medians = report["feature_medians"]
    model_names = list(bundle["pipelines"].keys())
    selected_model = st.selectbox(
        "Model for simulation:",
        options=model_names,
        index=model_names.index(bundle["best_model_name"]),
        help="Compare smooth linear behavior against tree-based step responses.",
    )
    sim_pipeline = bundle["pipelines"][selected_model]

    with st.expander("Baseline Student Profile", expanded=False):
        b1, b2, b3, b4 = st.columns(4)
        base_gender = b1.selectbox("Gender", ["Male", "Female"], key="sim_gender")
        base_support = b2.selectbox("Parental Support", PARENTAL_SUPPORT_ORDER, index=1, key="sim_support")
        base_prev = b3.slider("Previous Grade", 40, 100, int(round(medians["PreviousGrade"])), key="sim_prev")
        base_extra = b4.selectbox("Extracurriculars", [0, 1, 2, 3], index=1, key="sim_extra")
        base_online = st.radio("Online Classes Taken", ["Yes", "No"], horizontal=True, key="sim_online")

    # Baseline profile using dataset medians for study & attendance
    baseline_row = {
        "AttendanceRate": round(medians["AttendanceRate"]),
        "StudyHoursPerWeek": round(medians["StudyHoursPerWeek"]),
        "PreviousGrade": base_prev,
        "ExtracurricularActivities": base_extra,
        "Study Hours": round(medians["Study Hours"], 1),
        "Attendance (%)": round(medians["Attendance (%)"]),
        "ParentalSupport": base_support,
        "Gender": base_gender,
        "Online Classes Taken": True if base_online == "Yes" else False,
    }

    st.markdown('<div class="section-title">Interactive Controls</div>', unsafe_allow_html=True)
    s1, s2, s3, s4 = st.columns(4)
    sim_weekly_study = s1.slider("Study Hours / Week", 0, 45, int(baseline_row["StudyHoursPerWeek"]))
    sim_attendance_rate = s2.slider("Attendance Rate (%)", 50, 100, int(baseline_row["AttendanceRate"]))
    sim_daily_study = s3.slider("Daily Study Hours", 0.0, 8.0, float(baseline_row["Study Hours"]), step=0.1)
    sim_attendance_pct = s4.slider("Attendance (%)", 40, 100, int(baseline_row["Attendance (%)"]))

    simulated_row = dict(
        baseline_row,
        StudyHoursPerWeek=sim_weekly_study,
        AttendanceRate=sim_attendance_rate,
        **{"Study Hours": sim_daily_study, "Attendance (%)": sim_attendance_pct},
    )

    try:
        baseline_pred = float(predict_grade(sim_pipeline, pd.DataFrame([baseline_row]))[0])
        sim_pred = float(predict_grade(sim_pipeline, pd.DataFrame([simulated_row]))[0])
        delta_pred = sim_pred - baseline_pred

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_metric_card("Baseline Grade", f"{baseline_pred:.2f}", "At median habits", accent="sky")
        with k2:
            render_metric_card("Simulated Grade", f"{sim_pred:.2f}", f"Using {selected_model}", accent="")
        with k3:
            accent = "green" if delta_pred >= 0 else "red"
            render_metric_card("Projected Change", f"{delta_pred:+.2f}", "vs baseline profile", accent=accent)
        with k4:
            status_txt = "PASS" if sim_pred >= PASS_THRESHOLD else "AT RISK"
            status_acc = "green" if sim_pred >= PASS_THRESHOLD else "red"
            render_metric_card("Status", status_txt, f"Pass threshold: {PASS_THRESHOLD:.0f}", accent=status_acc)

        st.write("")
        # Build sweep curves while holding other features fixed at simulated values
        study_grid = np.linspace(0, 45, 46)
        study_sweep_df = pd.DataFrame([simulated_row] * len(study_grid))
        study_sweep_df["StudyHoursPerWeek"] = study_grid
        study_preds = predict_grade(sim_pipeline, study_sweep_df)

        att_grid = np.linspace(50, 100, 51)
        att_sweep_df = pd.DataFrame([simulated_row] * len(att_grid))
        att_sweep_df["AttendanceRate"] = att_grid
        att_preds = predict_grade(sim_pipeline, att_sweep_df)

        c_left, c_right = st.columns(2)
        with c_left:
            fig_sw = go.Figure()
            fig_sw.add_trace(
                go.Scatter(
                    x=study_grid,
                    y=study_preds,
                    mode="lines",
                    name="Predicted Grade",
                    line=dict(color=PRIMARY_COLOR, width=3),
                )
            )
            fig_sw.add_trace(
                go.Scatter(
                    x=[sim_weekly_study],
                    y=[sim_pred],
                    mode="markers",
                    name="Your Selection",
                    marker=dict(color=DANGER_COLOR, size=12, line=dict(color="#FFFFFF", width=2)),
                )
            )
            fig_sw.add_hline(
                y=PASS_THRESHOLD,
                line_dash="dash",
                line_color=SUCCESS_COLOR,
                annotation_text="Pass (70)",
            )
            fig_sw.update_layout(
                title="Predicted Grade vs Study Hours / Week",
                xaxis_title="Study Hours Per Week",
                yaxis_title="Predicted Final Grade",
            )
            show_chart(style_plotly(fig_sw, height=390))

        with c_right:
            fig_att = go.Figure()
            fig_att.add_trace(
                go.Scatter(
                    x=att_grid,
                    y=att_preds,
                    mode="lines",
                    name="Predicted Grade",
                    line=dict(color=SECONDARY_COLOR, width=3),
                )
            )
            fig_att.add_trace(
                go.Scatter(
                    x=[sim_attendance_rate],
                    y=[sim_pred],
                    mode="markers",
                    name="Your Selection",
                    marker=dict(color=DANGER_COLOR, size=12, line=dict(color="#FFFFFF", width=2)),
                )
            )
            fig_att.add_hline(
                y=PASS_THRESHOLD,
                line_dash="dash",
                line_color=SUCCESS_COLOR,
                annotation_text="Pass (70)",
            )
            fig_att.update_layout(
                title="Predicted Grade vs Attendance Rate (%)",
                xaxis_title="Attendance Rate (%)",
                yaxis_title="Predicted Final Grade",
            )
            show_chart(style_plotly(fig_att, height=390))

        st.caption(
            "Tip: Try switching between **Linear Regression**, **Random Forest**, and "
            "**Gradient Boosting** above to see how linear vs tree-based models respond "
            "differently across the slider range."
        )
    except Exception as exc:
        st.error(f"Simulation failed: {exc}")


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()

    # Load and clean data with friendly error handling
    try:
        raw_df, model_df, display_df, report = load_and_clean_data(str(DATA_FILE))
    except FileNotFoundError as exc:
        st.error(f"📁 File Not Found: {exc}")
        st.stop()
    except ValueError as exc:
        st.error(f"⚠️ Invalid Dataset Format: {exc}")
        st.stop()
    except Exception as exc:
        st.error(f"❌ Unexpected error while loading the dataset: {exc}")
        st.stop()

    # Train models once and cache via @st.cache_resource
    try:
        signature = (int(len(model_df)), float(model_df[TARGET_COL].sum()))
        bundle = train_models(model_df, signature)
    except Exception as exc:
        st.error(f"❌ Failed to train models: {exc}")
        st.stop()

    # Sidebar navigation
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <h2>🎓 Student Perf. AI</h2>
                <p>Grade Prediction & Analytics</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            options=[
                "🏠 Home",
                "📊 Data Explorer",
                "📈 Model Performance",
                "🎯 Predict",
                "🧪 What-If Simulator",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("**Active Model**")
        best_r2 = float(bundle["metrics_df"].iloc[0]["R2"])
        st.markdown(
            f'<span class="badge badge-info">{bundle["best_model_name"]}</span>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"Rows: `{report['clean_rows']}` · Pass ≥ `{PASS_THRESHOLD:.0f}` · "
            f"Test R²: `{best_r2:.4f}`"
        )

    # Route to selected page
    if page == "🏠 Home":
        render_home_page(raw_df, display_df, report, bundle)
    elif page == "📊 Data Explorer":
        render_data_explorer_page(display_df, report)
    elif page == "📈 Model Performance":
        render_model_performance_page(bundle)
    elif page == "🎯 Predict":
        render_predict_page(bundle, report)
    elif page == "🧪 What-If Simulator":
        render_what_if_page(bundle, report)


if __name__ == "__main__":
    main()

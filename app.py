"""Streamlit web application for predicting diabetes risk using a Linear SVM."""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATA_PATH = Path(__file__).resolve().parent / "data" / "diabetes.csv"

FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET_COLUMN = "Outcome"


@st.cache_data
def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load and validate the diabetes dataset from disk."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at '{csv_path}'.")

    df = pd.read_csv(csv_path)
    required_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        missing_list = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing_list}")

    return df


@st.cache_resource
def train_model(df: pd.DataFrame) -> tuple[Pipeline, float, int, int]:
    """Split data, fit a leak-free StandardScaler + Linear SVM pipeline, and evaluate."""
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=2,
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel="linear")),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_test_pred = pipeline.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_test_pred)

    return pipeline, float(test_accuracy), len(X_train), len(X_test)


def main() -> None:
    """Render the Streamlit Diabetes Prediction interface."""
    st.set_page_config(
        page_title="Diabetes Prediction System",
        page_icon="🩺",
        layout="centered",
    )

    st.title("🩺 Diabetes Prediction System")
    st.write(
        "Enter patient clinical measurements below to predict diabetes risk "
        "using a Linear Support Vector Machine (SVM) trained on the Pima Indians "
        "Diabetes dataset."
    )

    try:
        df = load_dataset(DATA_PATH)
        pipeline, test_accuracy, train_size, test_size = train_model(df)
    except (FileNotFoundError, ValueError, pd.errors.EmptyDataError) as exc:
        st.error(f"Failed to initialize model: {exc}")
        st.stop()

    with st.sidebar:
        st.title("📊 Model Information")
        st.success(f"Test Accuracy (80/20 split): {test_accuracy * 100:.2f}%")
        st.info("Model: StandardScaler + Linear SVM (`SVC(kernel='linear')`)")
        st.caption(
            f"Dataset: {len(df)} samples ({train_size} train / {test_size} test)"
        )

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            pregnancies = st.number_input(
                "Pregnancies", min_value=0, max_value=20, value=1, step=1
            )
            glucose = st.number_input(
                "Glucose Level (mg/dL)",
                min_value=0.0,
                max_value=300.0,
                value=120.0,
                step=1.0,
            )
            bp = st.number_input(
                "Blood Pressure (mm Hg)",
                min_value=0.0,
                max_value=200.0,
                value=70.0,
                step=1.0,
            )
            skin = st.number_input(
                "Skin Thickness (mm)",
                min_value=0.0,
                max_value=120.0,
                value=20.0,
                step=1.0,
            )

        with col2:
            insulin = st.number_input(
                "Insulin Level (mu U/ml)",
                min_value=0.0,
                max_value=900.0,
                value=80.0,
                step=1.0,
            )
            bmi = st.number_input(
                "BMI (kg/m²)",
                min_value=0.0,
                max_value=80.0,
                value=25.0,
                step=0.1,
                format="%.1f",
            )
            dpf = st.number_input(
                "Diabetes Pedigree Function",
                min_value=0.0,
                max_value=3.0,
                value=0.500,
                step=0.01,
                format="%.3f",
            )
            age = st.number_input(
                "Age (years)", min_value=1, max_value=120, value=30, step=1
            )

        submitted = st.form_submit_button("🔍 Predict")

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "Pregnancies": pregnancies,
                    "Glucose": glucose,
                    "BloodPressure": bp,
                    "SkinThickness": skin,
                    "Insulin": insulin,
                    "BMI": bmi,
                    "DiabetesPedigreeFunction": dpf,
                    "Age": age,
                }
            ],
            columns=FEATURE_COLUMNS,
        )

        prediction = pipeline.predict(input_df)

        st.subheader("Prediction Result")
        if prediction[0] == 0:
            st.success("✅ Prediction: NOT Diabetic (Outcome = 0)")
        else:
            st.error("🚨 Prediction: Diabetic (Outcome = 1)")

    st.markdown("---")
    st.caption(
        "Built with Python, Streamlit, and scikit-learn. "
        "For educational and demonstration purposes only — not a medical diagnosis."
    )


if __name__ == "__main__":
    main()

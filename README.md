# Diabetes Prediction System (`mlc_Project`)

An end-to-end Machine Learning classification project that explores clinical diagnostic data and deploys a Linear Support Vector Machine (SVM) model via an interactive **Streamlit** web application to predict diabetes risk.

---

## Project Overview

This repository combines exploratory data analysis, model experimentation, and a lightweight inference web interface:

- **`diabetes project.ipynb`**: Performs Exploratory Data Analysis (EDA), feature/target separation, stratified train-test splitting, feature standardization, model training/evaluation (**Linear SVM** and **Logistic Regression**), and single-sample inference on `data/diabetes.csv`.
- **`app.py`**: Serves an interactive Streamlit web UI (`Diabetes Prediction System`) backed by a cached `scikit-learn` `Pipeline` (`StandardScaler` + `SVC(kernel='linear')`) trained on `data/diabetes.csv`, displaying hold-out test accuracy and real-time predictions for patient inputs.
- **`data/insurance.csv`**: Included in `data/` as an additional tabular medical dataset (`1,338` rows × `7` columns), though it is not currently referenced by `diabetes project.ipynb` or `app.py`.

---

## Repository Structure

```text
mlc_Project/
├── app.py                   # Streamlit web application for diabetes prediction
├── diabetes project.ipynb   # EDA, preprocessing, model training & evaluation notebook
├── data/
│   ├── diabetes.csv         # Diabetes dataset used by notebook & app (768 rows × 9 cols)
│   └── insurance.csv        # Insurance dataset stored in repo (1,338 rows × 7 cols; unused)
├── requirements.txt         # Python dependencies
├── .gitignore               # Ignore rules for checkpoints, caches, venvs, and artifacts
└── README.md                # Project documentation
```

---

## Dataset Summary

### 1. `data/diabetes.csv` (Active Dataset)
- **Shape:** `768` rows × `9` columns (`0` empty/null cells)
- **Role:** Used for EDA, model training, evaluation, and live prediction in both `diabetes project.ipynb` and `app.py`.
- **Columns:**
  - **Features (`8`):** `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`
  - **Target (`1`):** `Outcome` (`0` = Non-Diabetic: `500` samples; `1` = Diabetic: `268` samples)
- **Data Quality Note:** Several clinical features contain `0` values representing missing/unrecorded measurements in the raw data (`Glucose`: `5`, `BloodPressure`: `35`, `SkinThickness`: `227`, `Insulin`: `374`, `BMI`: `11`).

### 2. `data/insurance.csv` (Unused in Current Code)
- **Shape:** `1,338` rows × `7` columns (`0` empty/null cells)
- **Columns:** `age`, `sex`, `bmi`, `children`, `smoker`, `region`, `charges`
- **Role:** Stored in the repository (`data/insurance.csv`); not currently loaded by `diabetes project.ipynb` or `app.py`.

---

## Setup & Installation

1. **Clone the repository**
   ```bash
   git clone <YOUR_REPO_URL>
   cd mlc_Project
   ```

2. **Create and activate a virtual environment**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run

### Run the Streamlit Web App
```bash
streamlit run app.py
```
Then open the local URL printed by Streamlit in your browser, enter patient clinical values, and click **Predict**.

### Run the Jupyter Notebook
If Jupyter is installed in your environment (e.g., via `pip install notebook` or `jupyterlab`):
```bash
jupyter notebook "diabetes project.ipynb"
```
> **Note:** After fixing pre-split scaling leakage and removing hardcoded comparison values, modeling and evaluation cell outputs in `diabetes project.ipynb` were cleared. Run **Kernel → Restart & Run All** to regenerate updated metrics and plots.

---

## Workflow & Modeling Summary

1. **Exploratory Data Analysis (`diabetes project.ipynb`)**:
   - Inspects schema, summary statistics (`.describe()`), class counts (`500` vs. `268`), and feature averages grouped by `Outcome`.
   - Visualizes target class counts, feature correlation heatmap, and `Age` vs. `BMI` scatter distribution.
2. **Train-Test Split & Standardization**:
   - Uses a stratified 80/20 split (`train_test_split(..., test_size=0.2, stratify=y, random_state=2)` → `614` train / `154` test samples).
   - Applies `StandardScaler` fit strictly on `X_train` (and wrapped inside a `scikit-learn` `Pipeline` in `app.py`) to avoid test-set data leakage.
3. **Models Evaluated**:
   - **Linear SVM (`SVC(kernel='linear')`)**: Primary model in `diabetes project.ipynb` and deployed in `app.py`.
   - **Logistic Regression (`LogisticRegression()`)**: Baseline comparison model in `diabetes project.ipynb`.
4. **Recorded Metrics Note**:
   - In the original notebook execution *prior* to fixing pre-split `StandardScaler` data leakage, the recorded scores were **78.66%** (`0.7866`) training accuracy and **77.27%** (`0.7727`) test accuracy for Linear SVM, and **75.97%** (`0.7597`) test accuracy for Logistic Regression.
   - Re-run `diabetes project.ipynb` (or launch `app.py`) in your Python environment to observe the exact post-fix hold-out test accuracy on the leak-free pipeline.

---

## Known Limitations & Future Improvements

- **Zero-Value Imputation:** Physiologically invalid zeros in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` are currently left as-is; median or iterative imputation inside a `ColumnTransformer` could improve clinical validity.
- **Richer Evaluation Metrics:** Accuracy alone on a `500` / `268` imbalanced target can mask false negatives; adding stratified k-fold cross-validation, ROC-AUC, precision, recall, F1-score, and confusion matrices is recommended.
- **Model Exploration & Persistence:** Experiment with non-linear kernels or tree-based ensembles (e.g., Random Forest, Gradient Boosting) using cross-validation, and serialize trained pipelines for larger workloads.
- **Insurance Dataset Integration:** `data/insurance.csv` can be paired with a dedicated regression notebook/module for medical cost prediction.

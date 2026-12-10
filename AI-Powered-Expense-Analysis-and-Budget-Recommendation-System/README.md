# FinSight: AI-Powered Expense Analysis and Budget Recommendation System

An end-to-end personal finance analytics, transaction classification, and explainable budget recommendation application built with Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, and Streamlit.

---

## Problem Statement

Raw bank and UPI transaction exports typically contain noisy merchant descriptions (`UPI/412398712345/SWIGGY...`, `POS XXXX4421...`), inconsistent formatting, and no standardized expense categories. Simple expense trackers either require tedious manual tagging or produce misleading advice—such as labeling spending "well balanced" purely from category percentages while ignoring that total spending exceeds monthly income.

This project solves both problems by pairing a leakage-resistant NLP/ML transaction categorizer with Pandas/NumPy financial analytics, exploratory data analysis, and a transparent rule-based budget recommendation engine.

---

## Key Features

- **Overview Dashboard**: Dynamic, equivalent-period tracking of monthly income, net expenses, monthly surplus/deficit, savings rate (including negative rates), income utilization, remaining budget, MoM spending change, and recent transactions.
- **Transaction Management**: Search, date/category/amount/review filtering, sorting, ML confidence indicators, manual category overrides persisted across the session, and filtered CSV export.
- **Exploratory Data Analysis (EDA)**: Data quality audit (missing values, rejected rows, duplicate flagging), descriptive statistics (`mean`, `median`, `std`, `IQR`, `skewness`), histograms, category box plots, monthly-by-category heatmaps, day-of-week patterns, IQR anomaly detection, and pivot tables.
- **Budget Planning & Explainable Recommendations**: Configurable category limits, essential vs. discretionary classifications, savings targets, actual-vs-planned budget variance, and 12 deterministic recommendation rules with severity levels, supporting figures, and transparent impact estimates.
- **Time-Aware Expense Forecasting (Conditional)**: Compares `Historical Mean`, `3-Month Moving Average`, and `Linear Trend Regression` via rolling-origin validation (`MAE` and `RMSE`) only when at least 6 months of chronological history are present.
- **ML & Model Insights**: Transparent reporting of inner cross-validation scores, untouched test-set metrics, confusion matrix heatmap, model comparison, per-category classification report, dataset limitations, and an interactive confidence sandbox.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Language & Runtime** | Python 3.14, Node.js (React 18 + Vite) |
| **Data Processing & Analytics** | Pandas, NumPy |
| **Machine Learning & NLP** | Scikit-learn (`Pipeline`, `FeatureUnion`, `TfidfVectorizer`, `ComplementNB`, `LogisticRegression`, `CalibratedClassifierCV(LinearSVC)`, `MultinomialNB`, `RandomForestClassifier`), Regex normalization, Joblib |
| **Visualization** | Matplotlib, Seaborn |
| **Web API & UI** | FastAPI + Uvicorn serving React 18 SPA (with legacy-compatible Streamlit `app.py` preserved) |
| **Testing** | Pytest (including FastAPI `TestClient`) |

---

## Architecture & End-to-End Workflow

```text
+-----------------------+     +------------------------+     +---------------------------+
| CSV Upload / Built-in | --> |     DataProcessor      | --> |   ExpenseClassifier       |
| Sample / Benchmark    |     | Schema, aliases, dates,|     | Regex + Word/Char TF-IDF  |
|                       |     | refunds, duplicate flag|     | + ComplementNB + Conf.    |
+-----------------------+     +------------------------+     +---------------------------+
                                          |                                |
                                          v                                v
+-----------------------+     +------------------------+     +---------------------------+
|   Streamlit UI        | <-- |   FinancialAnalytics   | <-- |  Session Manual Overrides |
| 5 Tabs + Matplotlib   |     | KPIs, EDA, IQR Outliers|     |  & Category Corrections   |
| & Seaborn Visuals     |     | & Rolling Forecast     |     +---------------------------+
+-----------------------+     +------------------------+
          ^                               |
          |                               v
          +------------------ +------------------------+
                              |   BudgetRecommender    |
                              | 12 Explainable Rules   |
                              +------------------------+
```

1. **Ingestion (`src/data_processor.py`)**: Resolves column aliases (`date`/`transaction_date`, `description`/`narration`, `amount`/`debit`), validates types, separates income and refund rows, flags potential duplicates without deleting legitimate repeat purchases, and generates a `DataQualityReport`.
2. **ML Categorization (`src/nlp_engine.py`, `src/ml_classifier.py`)**: Strips UPI/POS/reference noise inside a single pickled Scikit-learn `Pipeline`, extracts word `(1, 2)` and character `char_wb (3, 5)` TF-IDF features, predicts categories, and flags predictions below the configurable confidence threshold (`0.55` default) for manual review.
3. **Analytics & Forecasting (`src/predictor.py`)**: Computes equivalent-period financial ratios, budget variance, IQR anomalies, recurring commitments, EDA pivots, and conditional rolling-origin forecasts.
4. **Rule-Based Recommendations (`src/recommender.py`)**: Clearly separates informational rule-based budgeting advice from ML categorization and statistical forecasts.
5. **Visualization & UI (`src/visualizer.py`, `app.py`)**: Renders restrained FinTech Light/Dark Slate interfaces and closes every Matplotlib figure immediately after rendering.

---

## ML Methodology & Actual Evaluation Results

### Why a Separate Synthetic Benchmark Was Created

The original `data/sample_data.csv` (500 rows, preserved unchanged) was generated from only 29 unique description strings. A conventional random 80/20 split leaks identical descriptions between training and test sets.

To benchmark generalization without template leakage, `data/generate_synthetic_benchmark.py` generates `data/synthetic_transactions_benchmark.csv` (**1,800 synthetic rows** across **6 categories** and **30 distinct merchant groups**, with simulated UPI, POS, ACH, reference ID, and abbreviation noise).

### Leakage-Resistant Evaluation Protocol

- **Outer Holdout**: `StratifiedGroupKFold(n_splits=5)` grouped by `merchant_group` held out 6 unseen merchant groups (**378 test rows**) as an untouched final test set, leaving 24 merchant groups (**1,422 training rows**).
- **Inner CV & Tuning**: `GridSearchCV` with 3-fold `StratifiedGroupKFold` ran strictly on the training partition (`scoring='f1_macro'`).
- **Identical Preprocessing**: Text normalization and TF-IDF fitting occurred strictly inside each fold via the Scikit-learn `Pipeline`.

### Measured Model Comparison (`models/model_metadata.json`)

| Candidate Model | Inner CV Macro-F1 (Mean ± Std) | Untouched Test Accuracy | Untouched Test Macro-F1 |
| :--- | :---: | :---: | :---: |
| **Complement Naive Bayes (Selected)** | **0.6371 ± 0.0623** | **0.8122** | **0.7810** |
| Calibrated LinearSVC | 0.6311 ± 0.1062 | 0.7407 | 0.6807 |
| Multinomial Naive Bayes | 0.6271 ± 0.0655 | 0.7698 | 0.7018 |
| Logistic Regression | 0.6221 ± 0.0959 | 0.7063 | 0.6649 |
| Random Forest | 0.4440 ± 0.0392 | 0.4021 | 0.3482 |
| *Legacy Logistic Regression (sample_data.csv)* | *N/A (evaluated on same test set)* | *0.5450* | *0.5006* |

**Selected Model Untouched Test Details (`Complement Naive Bayes`)**:
- **Accuracy**: `81.22%` (`0.8122`)
- **Macro Precision**: `0.8631`
- **Macro Recall**: `0.8257`
- **Macro F1-Score**: `0.7810`
- **Weighted F1-Score**: `0.7752`

---

## Budget Recommendation Logic

Unlike the legacy implementation (which returned *"Your spending is well balanced across categories!"* even when monthly spending was ₹101,502.45 against ₹50,000 income), `BudgetRecommender` evaluates 12 structured checks:
1. Income vs. expenditure & monthly surplus/deficit (Critical deficit alerts when expenses exceed income).
2. Unclamped savings rate (explicitly surfaces negative savings rates).
3. Savings goal gap against user-defined target rate.
4. Category budget overruns (actual monthly spend vs. planned monthly limit).
5. Essential vs. discretionary spending share.
6. Month-over-month spending spikes (`>= 15%`).
7. Recurring commitments/subscriptions across multiple months.
8. Category-level `1.5 × IQR` statistical outliers.
9. Single-category spending concentration (`> 35%`).
10. Alignment of total planned category limits with income.
11. Zero-income handling.
12. Historical sample sufficiency.

All recommendations include an explicit disclaimer noting they are informational rule-based budgeting assistance, not financial advice.

---

## Installation & Execution

```powershell
# 1. Navigate to the application directory
cd D:\ExpenseProject\AI-Powered-Expense-Analysis-and-Budget-Recommendation-System

# 2. Activate the existing virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Install runtime dependencies (if setting up a fresh environment)
pip install -r requirements.txt

# 4. Optional: install testing dependencies
pip install -r requirements-dev.txt

# 5. Train and evaluate the ML pipeline (regenerates models/classifier.pkl and models/model_metadata.json)
python train_model.py

# 6. Run automated tests
python -m pytest tests -v

# 7. Build React frontend (if modified) & launch FastAPI + React UI
npm --prefix frontend install
npm --prefix frontend run build
uvicorn api.server:app --host 127.0.0.1 --port 8502

# (Optional) Launch preserved Streamlit interface
streamlit run app.py --server.port 8501
```

---

## Dataset Limitations & Scope

- Both `data/sample_data.csv` and `data/synthetic_transactions_benchmark.csv` are **synthetically generated** datasets and do not represent real-world banking distributions or multi-year seasonal consumer behavior.
- Under `StratifiedGroupKFold` by `merchant_group`, unseen merchant brands whose phrasing shares ambiguous tokens across categories (e.g., `"ticket"` in both cinema and travel) remain challenging for text-only models; low-confidence predictions are flagged for manual user review.
- This is a local single-user analytical application and is not packaged as a multi-tenant cloud service with bank-API integrations.

## Future Improvements

- Active learning loop that persists user-corrected categories into a local feedback dataset for periodic retraining.
- Support for multi-currency conversion and bank-specific PDF/OFX parsers.
- Multi-category forecasting with holiday/seasonal indicators once 18+ months of real transaction history are available.

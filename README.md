# Smart Cleaner

A web app that prepares any tabular dataset (CSV or Excel) for Machine Learning. It profiles every column, finds anomalies, recommends a cleaning step with a numeric justification, applies your choices without data leakage, and exports the cleaned data with a per-feature Excel report.

It is generic: nothing is tied to one dataset. The tests run the full flow on iris, wine, diabetes and a multi-sheet Excel file.

## Workflow

1. **Import:** upload a CSV (`,` or `;` separator, European decimals supported) or an Excel file and pick the sheet. Choose supervised (with a target column) or unsupervised. You can correct the inferred column types.
2. **EDA:** types, statistics, missing values, outliers, distributions and a correlation heatmap, all computed on the training split.
3. **Clean** reviews missing values, outliers, encoding, scaling and [ordinal advice](docs/pearson.md). Click **Apply cleaning & transformations**. Changing a choice requires another apply.
4. **Features** creates arithmetic predictors and previews Filter, RFE, forest importance or [Pearson selection](docs/pearson.md). Keep all predictors to skip selection.
5. **Training** compares algorithms, optionally tunes parameters and saves the winner locally.
6. **Evaluation** shows fold scores, pooled validation metrics and classification diagnostics. Select a trial for its confusion matrix and ROC curve.
7. **Prediction** accepts original values and applies the saved transformations. Saved models work without a new upload.
8. **Export** downloads the configured training and test partitions, report and log. Unsupervised projects can go straight from cleaning to export.

## Training and prediction

For imbalanced classification, open **Training → Class balancing**. Leave it off for a reference run. Choose **SMOTE** for numeric predictors or **SMOTENC** for mixed numeric and categorical predictors. Each fold needs at least two training examples per class. Compare F2 on the same folds.

Balancing runs after feature selection on each training fold and again on the final training partition. It never changes validation rows, held-out data, exports or prediction inputs. Saved results show the synthetic row count. Existing environments should reinstall `backend/requirements.txt` before restarting the API.

Choose decision tree, random forest, KNN, SVM, Extra Trees, AdaBoost, Gradient Boosting or XGBoost for either task. Classification also supports logistic regression and Gaussian Naive Bayes. Regression also supports linear regression. In **Features**, zero denominators in derived ratios produce missing values handled by training median imputation.

Each fold fits preprocessing and selection on its training partition. Tuning compares two configurations per algorithm using the same folds. The winner maximizes binary or macro F2, or minimizes regression RMSE. Scores are validation estimates. The test partition stays separate.

Choose a saved model in **Prediction**. Open Groq and select **Generate example** to share the model summary, including field names and numeric ranges. Review the example before clicking **Fill prediction form**, then click **Predict**. Dataset rows and current form values stay local. Retrain older models to see training ranges and a baseline measured on the same validation folds.

### Local API

See [FastAPI documentation](http://127.0.0.1:8000/docs) for request schemas.

- `POST /train` accepts the configured session ID, revision, algorithms, settings, cleaning choices and optional derived features. Returns trial scores and the saved model ID.
- `GET /models` lists saved models with their required input fields.
- `GET /models/{id}/guide` returns input hints and a model summary.
- `POST /models/{id}/example` requests a synthetic example from Groq and validates it locally.
- `POST /predict` accepts a model ID and 1–1000 rows containing the original predictor fields. Omit the target and computed features. Classification also returns probabilities in the listed class order.

Models and fitted transformations stay under `data/models/`. Keep this single-user server local and load only its own trusted artifacts. Retrain after incompatible dependency changes. A failed MLflow write does not prevent local use.

For optional Groq chat, copy `backend/.env.example` to `backend/.env` if missing and set `GROQ_API_KEY`. Environment variables take priority over `.env`, followed by the legacy `.enc` file. Keep keys out of Git.

## Setup

Requirements: Python 3.12 and Node 24.

```bash
# backend
cd backend
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # on macOS/Linux: .venv/bin/python

# frontend
cd ../frontend
npm install
```

## Running

On Windows, double-click `start.bat` (or run it from a terminal). On the first run it creates the backend virtual environment and installs the frontend packages. It then starts the backend and the frontend, each in its own window, and opens http://localhost:5173 once the backend answers. To stop the app, close the two server windows.

To start them by hand, run both, then open http://localhost:5173.

```bash
# backend, from backend/ (API docs at http://localhost:8000/docs)
.venv/Scripts/python -m uvicorn app.main:app --reload

# frontend, from frontend/
npm run dev
```

If the repo sits in a OneDrive folder, `--reload` can miss edits. Restart the backend by hand after changing it.

## Tests

```bash
# backend, from backend/
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m pytest tests/test_rules_missing.py::test_skewed_numeric_gets_median -q   # one test

# frontend, from frontend/
npm test
```

## How recommendations work

- **No leakage.** Exact duplicate rows (and, in supervised mode, rows without a target) are removed first. The data is then split 80/20 with a fixed seed (`random_state=42`), stratified for classification. Every statistic and every fitted transformer (imputation values, outlier fences, encoders, scalers) comes from the training split only. The test split is only transformed.
- **Reproducible.** The same file with the same mode and target always gives the same split and the same numbers. Changing the mode, the target or the order of the rows in the file changes which rows land in train.
- **Fixed, defended thresholds.** Each rule (constant, ID-like, missing, outliers, skewness, encoding, scaling, correlation, imbalance, free text, dates) uses a plain threshold with a one-sentence justification. See [§8 of the design](docs/superpowers/specs/2026-11-17-smart-cleaner-design.md#8-rules-and-thresholds-one-sentence-defence-each).
- **Never crashes on a column.** If a rule fails on an unusual column, the column gets an "analysis failed" finding and is left unchanged.

## Export contents

The zip contains:

- `train.csv` and `test.csv`: the transformed splits. The target column is never transformed.
- `report.xlsx`, with three sheets:
  - **Dataset:** the file, mode, split and dataset-level findings.
  - **Features:** one row per column, with its statistics, anomalies, the recommendation and the transformation actually applied.
  - **Correlations:** highly correlated pairs.

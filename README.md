# honest-split

*Honest metrics for tabular AutoML: split first, fit on train, audit every step.*

**A Streamlit app that takes a tabular dataset through a leakage-safe pipeline (preprocessing, EDA, then automatic ML for regression, classification or forecasting) and records every step in a JSON audit trail.**

![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-%E2%89%A51.40-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%E2%89%A51.5-F7931E?logo=scikitlearn&logoColor=white)
![Keras 3](https://img.shields.io/badge/Keras%203-PyTorch%20backend-D00000?logo=keras&logoColor=white)

> The UI, code identifiers and internal documentation are in **Spanish**. See [`docs/`](docs/README.md).

The project rests on one rule: **metrics have to be honest.** The train/test split is fixed before any cleaning happens. Anything that learns from data (outlier bounds, imputers, encoders, scalers, transformations) is fitted on the training rows only. Every model also has to beat a naive baseline before the app reports it as useful.

## Pipeline

```mermaid
flowchart LR
    SRC["Data sources<br/>SQLite · CSV/Excel/Parquet/JSON<br/>PostgreSQL / MySQL (read-only)"] --> DB[(Local SQLite<br/>data/datos.db)]
    DB --> S["1 · Target + train/test split<br/>(before any repair)"]
    S --> O["Outliers<br/>bounds fitted on train"]
    O --> N["Missing values<br/>simple stats / KNN, fitted on train"]
    N -->|save| CLEAN[(datos_limpios)]
    CLEAN --> EDA["2 · EDA<br/>Plotly charts"]
    CLEAN --> ML["3 · ML"]
    ML --> SUP["Regression / classification<br/>5-fold CV + held-out test"]
    ML --> FC["Forecasting<br/>last 20 % of the series"]
    SUP & FC --> ART["Models (.joblib / .keras / .np)<br/>+ prediction tables"]
    S & O & N & SUP & FC --> AUD["experimentos/&lt;id&gt;.json<br/>audit trail"]
```

The original hand-drawn pipeline diagram is in [`app.png`](app.png).

## Key features

### Data sources
- A local SQLite database (`data/datos.db`) is the only entry point. External data is **imported as a copy** into that database, so the rest of the pipeline never changes.
- **Files:** CSV/TSV/TXT (separator and encoding detected automatically), Excel `.xlsx/.xlsm/.xls` with a sheet picker, Parquet, and JSON / JSON Lines (nested fields are flattened). The audit stores each file's SHA-256.
- **Remote databases:** PostgreSQL and MySQL/MariaDB through SQLAlchemy. Sessions are read-only transactions, nothing is pooled, and credentials stay **in memory only**: they never reach disk, logs, error messages or the audit file.

### Phase 1: Preprocessing
- **Split first:** the target and a 20 % test split are fixed before any repair. The split is temporal when there is a date column. Otherwise it is random with a fixed seed, stratified for classification.
- **No data leakage:** every statistic, bound, KNN model and encoder is fitted on train and then applied to train and test. The target is never imputed and never used as a feature. Removing outliers only deletes train rows.
- **Outliers, method chosen by distribution:** a Shapiro test (on a 500-row sample) picks **robust Z-score** (median ± 3.5·1.4826·MAD) for normal-looking data and **IQR** otherwise. Multivariate **Isolation Forest** is also available. Each outlier can be clipped, removed (train only), flagged or ignored. Only continuous columns are considered; binary and discrete columns are left out.
- **Missing values:** below **6 %**, a column is filled with the mean, median (if skewed) or mode, computed on train. At **6 % or more**, a **KNN** regressor or classifier fills it, with **k chosen by the elbow rule** (k = 1..20, averaged over 3 masked splits). The app falls back to median/mode when fewer than 50 known values exist.

### Phase 2: EDA
- Per-column summary plus Plotly charts by variable type (histogram + box plot, category bars, records per month) and a correlation heatmap. This phase is read-only.

### Phase 3: Machine learning
- **Problem type** is suggested from the target's dtype, and the user confirms it: regression, classification, or forecasting when a date column exists.
- **Encoding depends on cardinality:** columns with 15 categories or fewer get one-hot encoding. Higher-cardinality columns get ordinal encoding for tree models and **target encoding** (cross-fitted) for linear, KNN, SVM and neural models. ID-like columns are dropped, with a warning.
- **Skewness transforms:** `log1p` (for non-negative data) or **Yeo-Johnson** is suggested from the train rows, and each one can be switched off. Feature transforms apply only to non-tree models. When the target is transformed, metrics stay in the original scale, and a log-target uses **Duan smearing** so predictions are not biased low.
- **Model battery:** linear/logistic regression, decision tree, random forest, HistGradientBoosting, KNN, SVM, plus class-balanced variants when the minority class is below 20 %. Every model is compared on the same 5 CV folds, using RMSE for regression and macro F1 for classification.
- **Baselines must be beaten:** a dummy model (mean or majority class) can never win. The app warns when the best model improves on it by less than 5 %. The winner is retrained on all of train and **evaluated once** on the test set.
- **Neural network:** an optional MLP built with Keras 3 on the **PyTorch** backend. Early stopping uses a shuffled, stratified validation split with `min_delta` and `ReduceLROnPlateau`, then the network is retrained on 100 % of train up to the best epoch. It is saved as **`.keras`**, never `.h5`.
- **Forecasting:** the app detects the series frequency even when there are gaps, aggregates repeated dates, and chooses **ARIMA or SARIMA** (`auto_arima`) based on STL strength plus ACF. **NeuralProphet** is the second candidate, with naive and seasonal-naive baselines. The winner is refitted on the full series and predicts a horizon the user sets.

### Reproducibility and audit trail
- Each experiment writes one JSON file containing the environment (Python, library versions, **git commit** and dirty flag, **seeds** and thresholds) and every step with its parameters and a **data hash** (SHA-256 of the DataFrame).
- Writes are atomic and the JSON is strictly valid (no NaN). Models go to `experimentos/<id>/<NN>_<target>/`, and test/forecast predictions go to SQLite tables.
- The app's results are tied to the data version and parameters that produced them, so it never shows metrics from earlier data.

## Quickstart

```bash
# Python 3.12 is required (see below)
uv venv --python 3.12 .venv
uv pip install -r requirements.txt --python .venv/bin/python

# Build data/datos.db from the example CSVs in data/
.venv/bin/python data/cargar_demo.py

.venv/bin/streamlit run app.py
```

**Why Python 3.12 and the pins?** NeuralProphet sets the limits. It does not run on Python 3.14, and it needs `numpy<2`, which in turn forces `pyarrow<24`. It also uses `Series.view`, which pandas 3 removed (`pandas<3`), and it breaks with `torch>=2.6` because `torch.load` now defaults to `weights_only=True`. TensorFlow is not installed: Keras always runs on PyTorch.

### Example datasets

| Table | Shape | Try it for |
|---|---|---|
| `clientes` | 400 × 5, 40 nulls in `region` | regression (`gasto`), classification (`abandona`) |
| `ventas_mensuales` | 84 × 2 | monthly forecasting with seasonality |

## Project structure

```text
app.py                   Streamlit UI and session state (no statistics here)
core/
  db.py                  local SQLite: connect, list, read (+ type conversion), save
  auditoria.py           JSON audit trail: environment, steps, data hashes, artefact folders
  fuentes.py             file and remote-DB import
fases/
  particion.py           train/test split column (__particion)
  preprocesamiento.py    distribution check, outliers, missing-value plan, KNN + elbow
  codificacion.py        cardinality- and model-aware categorical encoding
  transformaciones.py    log1p / Yeo-Johnson suggestions, target wrapping
  eda.py                 variable types and Plotly charts
  ml.py                  problem type, preprocessor, model battery, CV, metrics, winner
  red_neuronal.py        Keras 3 / PyTorch MLP with a sklearn-like interface
  entrenamiento.py       supervised training orchestration and model saving
  forecasting.py         series building, ARIMA/SARIMA, NeuralProphet, naive baselines
data/                    example CSVs + cargar_demo.py (datos.db is not versioned)
docs/                    full documentation (Spanish)
experimentos/            audit JSONs, models (git-ignored)
```

## Documentation

All internal documentation is in Spanish, under [`docs/`](docs/README.md):

- [Architecture](docs/arquitectura.md): modules, data flow, session state, persistence
- [Phase 1 preprocessing](docs/fase1_preprocesamiento.md), [EDA](docs/fase2_eda.md), [Supervised ML](docs/fase3_ml.md), [Forecasting](docs/forecasting.md)
- [Data sources](docs/fuentes_de_datos.md), [Audit trail](docs/auditoria.md)
- [Design decisions (ADR log)](docs/decisiones.md), [History](docs/historial.md)
- **AI agents and contributors:** read [`docs/guia_para_ias.md`](docs/guia_para_ias.md) first. It lists the invariants that must not break (no leakage, the baseline never wins, `.keras` only, credentials never persisted, and others) and step-by-step recipes for extending the app.

## Status

This repository is meant as a **template and reference architecture**: fork it and extend it. What is in place: honest metrics with no leakage, robustness fixes, app state and a reproducible audit trail, loading from files and from remote PostgreSQL/MySQL, cardinality-aware encoding, skewness transforms, robust Z-score, an averaged elbow rule and revised neural-network early stopping. The full history is in [`docs/historial.md`](docs/historial.md).

## TODO

Improvement points, roughly ordered by impact. Contributions should respect the invariants in [`docs/guia_para_ias.md`](docs/guia_para_ias.md): no leakage, fit on train only, and the baseline always shown.

### Feature selection
- [ ] Feature-selection step before training, fitted inside each CV fold (never on the full data):
  - Filter methods: variance threshold, mutual information, correlation with the target.
  - Wrapper/embedded methods: L1 (Lasso / logistic L1), RFE-CV, permutation importance.
- [ ] Multicollinearity check (VIF, highly correlated pairs) with a warning and an optional drop.
- [ ] Leakage detector: flag features that are suspiciously predictive on their own (for example a single-feature AUC close to 1) or that are only known after the target.
- [ ] Feature importance and explainability for the winner: permutation importance, SHAP values, partial dependence plots.

### Testing and quality
- [ ] Automated test suite with `pytest`:
  - Unit tests per module (`fases/`, `core/`).
  - Property-based tests with `hypothesis` for preprocessing (no NaN left, train-only fitting, dtypes preserved).
  - End-to-end tests with `streamlit.testing.v1.AppTest`.
- [ ] Explicit **leakage regression tests**: a change that lets test rows influence any fit must fail CI.
- [ ] Integration tests against real PostgreSQL/MySQL servers (Docker / testcontainers). These connections are currently untested.
- [ ] CI on GitHub Actions: lint (`ruff`), type checking (`mypy`), tests, and a dependency vulnerability scan (`pip-audit`).
- [ ] `pyproject.toml` with locked dependencies (`uv lock`) and pre-commit hooks.

### Modelling
- [ ] Hyperparameter tuning with nested CV (Optuna or `RandomizedSearchCV`) on the top models, with a time budget.
- [ ] Stronger gradient boosting: LightGBM / XGBoost / CatBoost (CatBoost handles categoricals natively).
- [ ] Stacking / voting ensembles of the best models.
- [ ] Probability calibration (`CalibratedClassifierCV`) and decision-threshold tuning for imbalanced problems, plus precision-recall curves.
- [ ] Cost-sensitive metrics chosen by the user (for example the cost of a false negative versus a false positive).
- [ ] Confidence intervals for the test metrics (bootstrap) and statistical comparison of models (for example a corrected paired t-test across folds).
- [ ] Group-aware and time-aware CV (`GroupKFold`, `TimeSeriesSplit`) when rows are not independent.
- [ ] Multicollinearity-aware imputation: IterativeImputer (MICE) as an alternative to KNN.

### Forecasting
- [ ] Rolling-origin (expanding-window) validation with the test size equal to the horizon, plus the MASE metric.
- [ ] Prediction intervals (ARIMA `return_conf_int`, NeuralProphet quantiles) drawn as bands.
- [ ] NeuralProphet AR-Net (`n_lags`, `n_forecasts`), and reusing the ARIMA order on refit instead of a new `auto_arima` run.
- [ ] Exogenous regressors (SARIMAX, NeuralProphet future regressors), holidays and calendar features.
- [ ] More models: ETS / Theta, LightGBM on lag features, and sequence models (LSTM / TCN).
- [ ] Multiple series (hierarchical / global models).

### Data quality and EDA
- [ ] Data validation with a schema (`pandera` / Great Expectations): types, ranges, uniqueness, allowed categories.
- [ ] Duplicate-row detection and handling.
- [ ] Profiling report and target-oriented EDA (relationship of each feature with the target, class balance).
- [ ] Scalable EDA: sampling for plots, column pagination, `st.cache_data`.
- [ ] Text and datetime feature engineering (TF-IDF, cyclical encodings of month and weekday).

### MLOps and production
- [ ] Experiment tracking with MLflow, alongside the JSON audit trail.
- [ ] Model registry and versioning; batch prediction on new data that reuses the saved pipeline.
- [ ] Data and prediction drift monitoring (PSI, KS tests) with Evidently.
- [ ] Model card generated from the audit trail: data, metrics, limitations and intended use.
- [ ] Fairness checks across sensitive groups (`fairlearn`).
- [ ] Packaging: Dockerfile, deployment guide, and authentication if exposed beyond localhost.
- [ ] Verified SSL certificates for MySQL (currently encrypted without certificate verification).

### Findings from a hands-on test session

These come from using the app end to end in the browser: `clientes` for classification, `ventas_mensuales` for forecasting.

**Phase 1 · Preprocessing**
- [ ] The data preview takes the whole screen and captures the mouse scroll. Show a compact preview (about 5 rows) inside an expander, with a profile per column: type, % nulls, unique values.
- [ ] The internal column `__particion` appears in previews and in the column count ("6 columns"). Hide it from the user.
- [ ] The target defaults to the first column (`edad`). Suggest a likely target (the last column, binary columns, names such as *target/y/label*) and show the class balance or distribution before the user fixes it.
- [ ] Once fixed, the target and split cannot be changed without reloading. Add a "Change target" action.
- [ ] When the table has a date column, the temporal split is not suggested and the default stays "random". Suggest it automatically.
- [ ] The distribution check prints raw values (`Normal: True`, a p-value with 17 decimals, `ZSCORE`). Round the numbers, use plain language and show a histogram with the outlier bounds drawn on it.
- [ ] Outliers are reviewed one column at a time. Add an overview table of every column with its suggested method, the number of outliers and a recommended action.
- [ ] For time series, plain IQR/Z-score ignores trend and seasonality. Detect outliers on STL residuals instead.
- [ ] **KNN imputation that is no better than chance goes unnoticed.** In the test session `region` had a validation error of about 0.70 with 4 classes, roughly what random guessing gives. Compare against a mode/median baseline, fall back to it (or to an explicit "unknown" category) when KNN does not beat it, and say so in the app.
- [ ] After imputing, show what changed (number of values filled per column, distribution before and after), not just "No nulls".
- [ ] When loading another table, the warning says unsaved work will be discarded even though everything was saved. Word it according to the actual state.
- [ ] When returning to a phase, the page keeps the scroll position of the previous one. Scroll to the top.

**Phase 2 · EDA**
- [ ] **Perfectly correlated features (`ingreso`/`gasto`, r = 1.00) produce no warning.** Flag near-duplicate or collinear features (|r| > 0.95, VIF) and suggest dropping one of them.
- [ ] Add target-oriented views: each feature against the target, and the class balance.
- [ ] Add a summary table (types, nulls, statistics) before the plots.
- [ ] Icon names leak as text in expanders (`keyboard_arrow_down`) for screen readers and text extraction. Check the accessibility labels.

**Phase 3 · ML**
- [ ] The problem type is shown with technical wording (`clasificacion` without the accent, "'abandona' es object"). Use plain labels.
- [ ] A table with only a date column and a numeric target, split by time, gets *regression* as the suggestion. Suggest *forecasting* in that case.
- [ ] The progress bar reaches about 80% before the neural network starts, and the network takes most of the time. Weight the bar by expected cost and show an estimated time.
- [ ] Near-ties are reported as clear wins (logistic regression 0.7935 vs neural network 0.7904, with a standard deviation of 0.06; NeuralProphet 3.56 vs SARIMA 3.72 on a single split). Mark the models that are statistically tied and prefer the simplest one.
- [ ] The CV vs test gap (F1 0.79 → 0.71) gets no comment. Explain it, or warn when it is large.
- [ ] Minority-class recall is low (0.48 for "si") and nothing points it out. Offer decision-threshold tuning and a precision-recall curve.
- [ ] The results table shows noise columns (`error` = None, `mejor_epoca_por_fold`, a 0..n index). Show only what matters and move the details to an expander.
- [ ] Show feature importance for the winner and a download button for the predictions and the model.
- [ ] Forecasting: the frequency is shown as a pandas code (`MS`), the STL and ACF values are unrounded, and the ARIMA parameters appear as raw JSON. Show "monthly", round the numbers and format the parameters.
- [ ] Forecasting: plot the series before training, and draw prediction intervals.
- [ ] Forecasting: the test is 20% of the series (17 points) while the horizon is 12. Align the test window with the horizon.

**Audit and general**
- [ ] The audit page is a raw JSON tree. Add a readable timeline of the steps, a list of past experiments, and buttons to download and compare them.
- [ ] Mixed languages: the Streamlit widgets show English text ("Upload", "200MB per file") inside a Spanish UI.
- [ ] The current table's preview stays visible under the "Upload file" option, which is confusing. Show it only after a new file is chosen.
- [ ] The sidebar says "Pipeline". Use the app name (honest-split) and add a short "how it works" onboarding on the first screen.

### Usability
- [ ] UX redesign: guided step-by-step flow, progress indicators and clearer explanations of each decision.
- [ ] English UI (i18n); the UI and code are currently in Spanish.
- [ ] Export a full PDF/HTML report of an experiment.
- [ ] Re-run an experiment from its audit JSON (one-click reproducibility).
- [ ] Faster neural network training (currently 3–4 minutes for about 1,500 rows with 5-fold CV).

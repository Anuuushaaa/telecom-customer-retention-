# Telecom Customer Retention

**An end-to-end churn prediction, retention decision-support and MLOps platform.**

[![Continuous Integration](https://github.com/Anuuushaaa/telecom-customer-retention-/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Anuuushaaa/telecom-customer-retention-/actions/workflows/ci.yml)
[![Continuous Delivery](https://github.com/Anuuushaaa/telecom-customer-retention-/actions/workflows/cd.yml/badge.svg?branch=main)](https://github.com/Anuuushaaa/telecom-customer-retention-/actions/workflows/cd.yml)

This project combines statistical inference, machine learning, calibrated churn probabilities, explainable predictions and budget-constrained retention planning. It extends model development into a containerized application with model registration, API serving, batch monitoring and automated CI/CD.

## Highlights

| Metric | Result |
|---|---:|
| Original customer records | 7,043 |
| Optimized models compared | 3 |
| Champion validation ROC-AUC | 0.8397 |
| Champion validation Brier score | 0.1372 |
| Paired bootstrap resamples | 2,000 |
| Local tests passed (regression + live integration) | 1,756 |
| Regression tests | 1,741 |
| Live Docker integration tests | 15 |
| Registered model packages verified after restoration | 3 |
| Monitoring scenarios | 5 |
| Monitoring report artifacts | 87 + execution manifest |
| Containerized services running as non-root | 4 |
| Monitoring reference + validation predictions | 5,634 |
| Verified monitoring execution time (local) | 26.13 s |

## Architecture

```mermaid
flowchart TD
    A[Original IBM Telco dataset] --> B[Schema validation and cleaning]
    B --> C[Stratified train / validation / test split]
    C --> D[Feature engineering and train-only preprocessing]
    D --> E[Logistic Regression / XGBoost / TensorFlow ANN]
    E --> F[Optuna cross-validation]
    F --> G[Bootstrap evaluation and OOF calibration]
    G --> H[Threshold and business cost analysis]
    H --> I[MLflow model registry]
    I --> J[FastAPI champion serving]
    J --> K[Streamlit decision-support dashboard]
    J --> L[TreeSHAP explanations]
    J --> M[Evidently batch monitoring]
    M --> N[Integrity-checked reports and alerts]
    N --> K
```

## Dataset and methodology

Source: [IBM Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). The project uses the original 7,043-record dataset, with 19 customer predictors, a customer identifier and a binary churn target. The raw CSV is not committed to Git.

| Partition | Records | Purpose |
|---|---:|---|
| Training | 4,225 | Model fitting, cross-validation and out-of-fold calibration |
| Validation | 1,409 | Model comparison, threshold selection, business evaluation and monitoring |
| Reserved test | 1,409 | Excluded from the current upgrade's model selection and monitoring |

The split is stratified with random seed 42. The historical project previously evaluated a test partition; therefore the reserved test data is not represented as a pristine independent holdout for the upgraded project. All headline model metrics below are validation results.

### Data quality and feature engineering

- Schema, categorical domain, numeric range and customer-ID validation.
- Explicit handling of blank `TotalCharges` for zero-tenure customers and service-category normalization.
- Binary, ordinal and one-hot encoding; scaling fitted only on training data (within each fold for optimization).
- Four engineered features: `num_services_subscribed`, `avg_monthly_spend`, `tenure_bucket`, `is_electronic_check`.
- 29 transformed model features; customer IDs and target labels are excluded from predictors.

### Statistical analysis

The exploratory and inferential analysis includes Mann–Whitney U tests, chi-square tests, Cramér's V, logistic regression odds ratios with confidence intervals, Wald tests and likelihood ratio tests. The descriptive full-dataset logistic model achieved McFadden pseudo-R² of 0.2715. Contract and payment method were significant in grouped likelihood ratio tests. These are observational associations, not causal effects or independent predictive validation.

Reports: [odds ratios](reports/odds_ratios.csv) · [Wald tests](reports/wald_test_results.csv) · [likelihood ratio tests](reports/likelihood_ratio_results.csv) · [EDA figures](reports/figures/eda/).

## Model development and evaluation

Three classifiers were trained and optimized using Optuna with fold-local preprocessing. The study recorded 90 trials (64 completed and 26 pruned). Probability calibration compares uncalibrated, sigmoid and isotonic methods using out-of-fold training predictions; sigmoid calibration was selected for all three models.

| Optimized model | Validation ROC-AUC | 95% bootstrap CI | Calibrated Brier score |
|---|---:|---:|---:|
| Logistic Regression | 0.8388 | 0.8166–0.8603 | 0.137163 |
| XGBoost | 0.8397 | 0.8175–0.8611 | 0.137156 |
| TensorFlow ANN | 0.8351 | 0.8128–0.8567 | 0.138801 |

Paired stratified bootstrap comparisons did not establish a conclusive ROC-AUC advantage for any model. The intervals quantify validation sampling uncertainty conditional on the fitted models, not the uncertainty of the entire training and selection procedure.

![Optimized model comparison](reports/optimization/baseline_vs_optimized.png)

![Calibration reliability diagrams](reports/calibration/reliability_diagrams.png)

### Champion selection

The MLflow champion is **XGBoost, version 2**, with sigmoid calibration and a default classification threshold of 0.50. Logistic Regression (version 1) is the challenger; the TensorFlow ANN is registered as version 3. Promotion prioritizes simulated budget-constrained expected net benefit, with ROC-AUC and Brier score as tie-breakers.

| Calibrated champion validation metric at threshold 0.50 | Value |
|---|---:|
| Accuracy | 0.8013 |
| Average precision | 0.6448 |
| Precision | 0.6567 |
| Recall | 0.5267 |
| F1 | 0.5846 |
| Specificity | 0.9005 |

The registry and promotion reports explicitly distinguish uncalibrated and calibrated validation metrics. Legacy columns `validation_f1` and `validation_roc_auc` refer to uncalibrated predictions; `brier_score` refers to the selected calibrated probabilities. At threshold 0.50:

| Model | Uncalibrated F1 | Calibrated F1 | Uncalibrated Brier | Calibrated Brier |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.6234 | 0.5935 | 0.166213 | 0.137163 |
| XGBoost | 0.6200 | 0.5846 | 0.166021 | 0.137156 |
| TensorFlow ANN | 0.6175 | 0.5816 | 0.160697 | 0.138801 |

The paired bootstrap 95% interval for Logistic Regression minus XGBoost ROC-AUC is approximately −0.00655 to 0.00469. It includes zero. Logistic Regression also has a higher calibrated F1 at the default threshold. XGBoost is retained under the existing simulated business-value policy, not because statistical superiority has been established.

Reports: [registered models](reports/mlflow/registered_model_summary.csv) · [promotion summary](reports/mlflow/model_promotion_summary.csv). The historical `src/final_evaluation.py` evaluates an earlier uncalibrated Logistic Regression candidate, not the current champion; it is disabled by default and requires an explicit `--allow-historical-test` opt-in. It is not part of current model selection.

Threshold analysis also supports maximum F1, maximum F2, Youden's J and recall-oriented operating points. The API and dashboard allow threshold overrides without retraining.

## Business decision support

The retention simulator compares threshold-based, profitable-customer and budget-constrained targeting. Expected net benefit per customer is calculated as:

```
retained_value = monthly_charges × retention_months × contribution_margin
expected_net_benefit = churn_probability × retention_success_rate × retained_value
                       − contact_cost − incentive_cost
```

The baseline scenario assumes a $5 contact cost, $20 incentive, 30% retention success, 12 months of retained value, 40% contribution margin and a $10,000 campaign budget.

| Model | Expected net benefit under budget |
|---|---:|
| Logistic Regression | $18,636.68 |
| XGBoost | $18,750.65 |
| TensorFlow ANN | $17,766.76 |

Under these assumptions, the XGBoost strategy targets 400 customers, with simulated net ROI of approximately 187.5%. Its advantage over Logistic Regression is small ($113.97 using rounded totals). One-way, two-way and named-scenario sensitivity analyses explore how targeting decisions change under different assumptions.

**These are hypothetical expected values, not realized revenue, measured treatment effects or guaranteed returns.**

![Budget-constrained comparison](reports/business/budget_constrained_model_comparison.png)

## Explainability

The API provides individual and global TreeSHAP explanations for the XGBoost champion. Contributions are expressed in raw model log-odds, not calibrated probability changes. Additivity is checked against the model's raw output. The global report aggregates 1,409 validation customers; contract, tenure and fiber-optic internet service have the largest mean absolute contributions.

![Global SHAP feature importance](reports/shap/global_shap_importance.png)

## Application and API

The Streamlit application includes five tabs:

- **Single Customer:** manual entry or dataset lookup, calibrated churn risk and individual SHAP explanations.
- **Batch Prediction:** validated CSV uploads, chunked inference, risk bands and downloadable predictions.
- **Risk Analytics:** portfolio summaries, segment analysis, expected monthly revenue exposure and global SHAP.
- **Retention Simulator:** campaign economics, budget allocation and sensitivity analysis.
- **Model Monitoring:** historical data quality, drift, performance, alerts and report downloads.

FastAPI serves the active MLflow model, resolves the champion alias, validates request schemas and exposes readiness and model provenance. Batch prediction supports up to 1,000 customers per request by default.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | API health |
| GET | `/ready` | Model readiness |
| GET | `/model/info` | Active model metadata |
| POST | `/predict` | Single prediction |
| POST | `/predict/batch` | Batch predictions |
| POST | `/explain` | Individual TreeSHAP explanation |
| POST | `/explain/global` | Global TreeSHAP aggregation |

Interactive API documentation is available at `http://127.0.0.1:8000/docs` when the service is running.

## Model monitoring

Evidently monitors 23 raw-origin and engineered features, prediction drift, target drift, data quality and labeled model performance. The reference population is the training partition; the baseline current population is the validation partition. Four additional scenarios select subsets of validation customers to simulate distribution shifts.

| Scenario | Customers | Feature drift | Overall status |
|---|---:|---:|---|
| Baseline | 1,409 | 0 / 23 | PASS |
| Short tenure | 419 | 16 / 23 | CRITICAL |
| Month-to-month | 776 | 10 / 23 | CRITICAL |
| Fiber optic | 640 | 13 / 23 | CRITICAL |
| High monthly charges | 570 | 15 / 23 | CRITICAL |

The pipeline generates 55 alert assessments and 87 report artifacts, plus a SHA256 execution manifest. Reports are staged, verified and published as a generation. The dashboard checks report integrity and model provenance before displaying them. Critical alerts in simulated scenarios are expected and do not indicate that pipeline execution failed.

A fresh isolated monitoring run using the non-root container completed successfully in 26.13 seconds, processing 5,634 reference and validation predictions and publishing all 87 report artifacts plus the manifest. The overall monitoring status was CRITICAL because of simulated scenario alerts; the execution status was SUCCESS. Original tracked reports were preserved.

Monitoring is simulated batch analysis, not live temporal production monitoring. Subsets overlap the baseline, so performance changes are descriptive rather than independent statistical comparisons. No automatic retraining or promotion is triggered.

[Monitoring health summary](reports/monitoring/summary/monitoring_health_summary.json) · [Execution manifest](reports/monitoring/execution_manifest.json) · [Performance comparisons](reports/monitoring/performance/performance_scenario_comparison.csv).

## Model lifecycle and reproducibility

MLflow tracks baseline and optimized runs and registers the three calibrated model packages. The champion and challenger aliases resolve to XGBoost v2 and Logistic Regression v1 respectively; the TensorFlow ANN is v3. The API serves the champion without retraining. Registry reports distinguish raw and calibrated validation metrics.

A portable registry snapshot was restored with checksum, inventory, SQLite integrity and alias verification. All three restored models produced valid predictions on a ten-record smoke-test sample per model. A clean local Git clone was also prepared with the original dataset and privately supplied snapshot, and the MLflow, API and frontend containers started successfully. This verifies conditional reproducibility, not an independent public installation or a fresh model-training run. The clean-clone check preceded the non-root changes, which were subsequently tested against the local deployment.

## Technology stack

| Layer | Technologies |
|---|---|
| Data and statistics | Python 3.13.12, pandas, NumPy, SciPy, Statsmodels |
| Machine learning | scikit-learn, XGBoost, TensorFlow, Keras, Optuna |
| Explainability and visualization | SHAP, Matplotlib, Plotly |
| Model lifecycle | MLflow, SQLite |
| Serving and interface | FastAPI, Pydantic, Uvicorn, Streamlit, HTTPX |
| Monitoring | Evidently |
| Testing | pytest, pytest-cov, Coverage.py |
| Infrastructure | Docker, Docker Compose, GitHub Actions, GHCR |

## Repository structure

```text
.github/workflows/       CI and container delivery workflows
api/                     FastAPI, schemas, model serving, explanations
frontend/                API client, dashboards and decision-support logic
src/                     Training, statistics, evaluation, MLflow, monitoring
scripts/                 Dataset and portable registry preparation/restoration
tests/                   Regression and live integration tests
reports/                 Statistical, model, business, SHAP and monitoring outputs
models/                  Legacy baseline model artifacts
data/raw/                Original CSV (ignored by Git)
app.py                   Streamlit entry point
predict.py               Legacy baseline inference utility
Dockerfile.*             Four service-specific Dockerfiles
docker-compose.yaml      Local multi-service orchestration
requirements*.txt        Pinned dependency sets
```

## Getting started

### 1. Clone and prepare the environment

Requirements: Python 3.13.12, Git, and Docker with Compose for the full application. The following setup commands use Windows PowerShell; on Linux/macOS use `source .venv/bin/activate` instead.

```powershell
git clone https://github.com/Anuuushaaa/telecom-customer-retention-.git
cd telecom-customer-retention-
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-ci.txt
python -m pip check
python scripts/prepare_ci_data.py
```

The data preparation script retrieves the pinned original Kaggle dataset version, verifies its SHA256, size, schema and record count, and preserves an existing valid CSV. Expected destination: `data/raw/telco_churn.csv`. Dataset access depends on Kaggle availability and applicable access terms.

### 2. Run regression tests

```powershell
python -m pytest -q
```

For coverage and machine-readable test results:

```powershell
python -m pytest -q --cov=src --cov=api --cov=frontend --cov=app --cov=scripts --cov-config=.coveragerc --cov-report=term-missing --cov-report=xml --cov-report=html --junitxml=test-results/pytest-results.xml
```

The complete local suite passed on Windows with Python 3.13.12 and Docker Desktop: **1,756 passed (1,741 regression + 15 live integration), 50 warnings, 228.96 seconds**. The warnings include dependency deprecations and statistical edge cases. By default the 15 live tests are skipped unless explicitly enabled. Coverage includes branch coverage; it is not a claim of complete test coverage. Hosted CI for the latest workflow revision is verified separately through the Actions badges.

### 3. Prepare the model registry (required for live serving)

A fresh clone is sufficient for the regression suite and report inspection, but **not for live champion inference**. The active MLflow database and optimized model packages are intentionally not committed or baked into the container images. The tracked legacy pickles are not substitutes for the registered XGBoost champion.

For an existing local installation, retain the validated `docker_storage/` directory containing `mlflow.db` and `artifacts/`. The repository also contains utilities to migrate an existing MLflow store and sanitize, minimize and restore a portable registry snapshot. The verified snapshot archive (`ci_artifacts/telecom-registry-v1.zip`) is retained locally, not publicly distributed.

If you already have that trusted archive, run:

```powershell
python scripts/restore_ci_registry.py --archive ci_artifacts/telecom-registry-v1.zip --destination docker_storage
```

The script verifies the pinned SHA-256 (`94187160eca3b89e0ab4cbbd45bb9260f03f9c814359235b59f0ea277c7fea9b`), safely extracts and verifies 133 files, checks SQLite integrity and registry aliases, and refuses to overwrite an existing destination. The snapshot preserves the three model packages and aliases but is not a complete experiment-artifact backup. For an existing legacy MLflow store, `src/docker_migration.py` provides a separate migration utility; do not run restoration over an existing registry.

Without an existing registry or the trusted archive, the optimized models must be regenerated and registered using the training, optimization, calibration, packaging and promotion modules in `src/`. An independently validated fresh-clone registry regeneration recipe is not provided here. Do not load untrusted serialized model artifacts.

### 4. Start the Docker application

Once the original data and populated registry are available:

```powershell
docker compose up -d --build --wait --wait-timeout 300
docker compose ps
```

| Service | Local URL |
|---|---|
| Streamlit | http://127.0.0.1:8501 |
| FastAPI docs | http://127.0.0.1:8000/docs |
| MLflow | http://127.0.0.1:5000 |

The services bind published ports to localhost. The API must report readiness before inference. The registry and raw data are supplied through local mounts.

### Container security and storage permissions

All four images run with UID/GID `10001:10001` rather than root. The API, frontend and MLflow services were verified healthy under this identity, and the on-demand monitoring container successfully read the dataset and generated reports. Raw data is mounted read-only; the frontend report mount is read-only, while monitoring requires write access to reports. MLflow requires writable registry storage.

On Linux hosts, bind mounts retain host permissions: ensure UID/GID 10001 can read the required data and reports and write to `docker_storage/` and the monitoring output directory, using appropriate ownership or ACLs. Do not make directories world-writable. Linux host bind-mount compatibility has not been independently verified; local runtime verification used Windows Docker Desktop.

### 5. Run live integration tests and monitoring

With the three long-running services healthy:

```powershell
$env:RUN_DOCKER_INTEGRATION = "1"
python -m pytest tests/test_docker_integration.py -q
Remove-Item Env:RUN_DOCKER_INTEGRATION

docker compose --profile monitoring run --rm --build monitoring
```

The monitoring container runs on demand, writes reports to the mounted `reports/` directory and exits. It replaces the existing monitoring report generation on success. It does not change model aliases or retrain models. To preserve tracked reports during a verification run, use an isolated output mount:

```powershell
New-Item -ItemType Directory -Force -Path ci_artifacts/nonroot_monitoring_check
docker compose --profile monitoring run --rm --no-deps -v "${PWD}/ci_artifacts/nonroot_monitoring_check:/app/reports" monitoring
```

Stop the stack when finished:

```powershell
docker compose down
```

## CI/CD

```mermaid
flowchart LR
    A[Push or pull request] --> B[Regression tests and coverage]
    A --> C[Four Docker image builds]
    B --> D{Successful main push CI?}
    C --> D
    D -->|Yes| E[Publish four GHCR images]
    D -->|No| F[No delivery]
```

Continuous Integration uses Ubuntu 24.04 and pinned Python, prepares the original dataset, checks report integrity, runs regression tests with coverage, and builds all four Docker images. Push triggers include `main`, `upgrade/**` and `fix/**`; pull requests targeting `main` are also checked. Each image is checked for dependency compatibility, configured non-root identity and actual UID/GID 10001. Continuous Delivery runs after successful CI for a push to `main`, publishes Linux/amd64 images and verifies their digests. Images receive `latest` and `sha-<commit>` tags.

Image names:

- `ghcr.io/anuuushaaa/telecom-customer-retention--api`
- `ghcr.io/anuuushaaa/telecom-customer-retention--frontend`
- `ghcr.io/anuuushaaa/telecom-customer-retention--mlflow`
- `ghcr.io/anuuushaaa/telecom-customer-retention--monitoring`

Package access depends on GitHub package visibility and permissions. The images require external data and registry configuration for full operation. CI validates builds and regression tests; the 15 live-model integration tests were verified locally, not in hosted CI. Delivery is container publication, not cloud deployment.

## Limitations and responsible use

- This is a portfolio/research platform using historical observational data, not a deployed telecom production system.
- Model comparisons and business selection use validation data; no new independent external test result is claimed.
- Retention economics depend on hypothetical assumptions; causal uplift and actual campaign outcomes are not measured.
- Monitoring scenarios simulate population shifts, not chronological production drift.
- The local service configuration does not provide production authentication, authorization, rate limiting or a completed security audit.
- Raw data and the optimized registry are excluded from Git; the trusted snapshot is private, and public live inference is not available from a clone alone. Review applicable data and artifact redistribution rights before sharing them.
- Non-root execution reduces privileges but is not a complete security audit. Linux bind-mount permissions remain unverified.
- No automatic retraining, model promotion or cloud deployment is implemented in CI/CD.

## Author

Anusha Anil — B.Sc. Statistics & Computer Science

[GitHub](https://github.com/Anuuushaaa) · [LinkedIn](https://www.linkedin.com/in/anusha-anil-29771b2b8/)

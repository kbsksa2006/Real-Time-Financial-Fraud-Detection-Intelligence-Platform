# 🛡️ Real-Time Financial Fraud Intelligence Platform

[![Python](https://img.shields.io/badge/Python-3.11-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.103.0-009688.svg?style=flat&logo=FastAPI&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.26.0-FF4B4B.svg?style=flat&logo=Streamlit&logoColor=white)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-Tuned-blue.svg)](https://xgboost.readthedocs.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3.0-F7931E.svg?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg?style=flat&logo=Docker&logoColor=white)](https://www.docker.com/)

A production-grade, end-to-end Machine Learning system designed to predict financial transaction fraud in real-time. Built on the IEEE-CIS Fraud Detection dataset, this project goes far beyond a standard Jupyter Notebook to demonstrate **rigorous ML engineering, strict leakage prevention, probability calibration, and business-value thresholding**.

This portfolio project highlights the complete ML lifecycle: from temporal feature engineering to deploying a decoupled microservices architecture (FastAPI inference engine + Streamlit analytics dashboard).

---

## 🧠 Key Data Science & ML Rigor Highlights

This platform was built with the mindset of a Senior Machine Learning Engineer, specifically addressing the real-world pitfalls of tabular financial modeling:

1. **Strict Temporal Leakage Prevention**:
   - Random train/test splits are invalid for financial data. The data was split **chronologically** (70% Train, 15% Validation, 15% Test) based on `TransactionDT`.
   - Velocity features (e.g., historical user spend) were computed using `.shift(1).expanding().mean()` on chronologically sorted data, strictly preventing "future-peeking" where a current transaction's amount bleeds into its historical average.

2. **K-Fold Target Encoding**:
   - Categorical variables were target-encoded using K-Fold Out-of-Fold (OOF) mapping, fitted *exclusively* on the training set and mapped identically to Validation and Test sets to prevent target leakage.

3. **Probability Calibration (Brier Score Optimization)**:
   - Tree-based models (like XGBoost) output pseudo-probabilities that do not reflect true likelihoods.
   - Using the Validation set, I compared **Platt Scaling (Sigmoid)** against **Isotonic Regression**. Isotonic Regression minimized the Brier Score from `0.0825` (Raw) to `0.0222` (Calibrated).

4. **Business Cost Matrix Optimization**:
   - Instead of using the arbitrary default classification threshold of `0.5` or maximizing abstract metrics like F1, the decision threshold was tuned against a real-world **Business Cost Matrix**:
     - *False Negative (Missed Fraud)* = **$500 Cost**
     - *False Positive (Unnecessary Manual Review)* = **$25 Cost**
   - By lowering the threshold to the cost-optimal `0.05`, the platform saved **$329,200** on the out-of-time Test set compared to the default 0.5 threshold.

5. **Explainable AI (SHAP)**:
   - The platform generates both **Global Feature Importance** (which features drive risk overall) and **Local Waterfall Explanations** (why a specific transaction was blocked), catering to incident response and audit teams.

---

## 🏗️ Architecture

```mermaid
graph TB
    subgraph "Data Layer"
        DS[("IEEE-CIS Dataset<br/>(CSV Files)")]
        PG[("PostgreSQL<br/>Database")]
    end

    subgraph "ML Pipeline Layer"
        EDA["EDA &<br/>Data Quality"]
        FE["Leakage-Safe<br/>Feature Engineering"]
        TRAIN["Model Training<br/>& Comparison"]
        CAL["Probability<br/>Calibration"]
        THR["Threshold<br/>Optimization"]
        ANOM["Anomaly Detection<br/>Experiment"]
        XAI["Explainability<br/>(SHAP)"]
        MON["Monitoring<br/>Module"]
    end

    subgraph "Inference Layer"
        API["FastAPI<br/>Service"]
        VAL["Input<br/>Validation"]
        FP["Feature<br/>Processing"]
        INF["Calibrated<br/>Inference"]
        EXP["Explanation<br/>Generator"]
    end

    subgraph "Presentation Layer"
        DASH["Streamlit<br/>Dashboard"]
    end

    subgraph "Infrastructure"
        DOCKER["Docker<br/>Compose"]
    end

    DS --> EDA --> FE --> TRAIN --> CAL --> THR
    FE --> ANOM
    THR --> XAI
    THR --> MON

    API --> VAL --> FP --> INF --> EXP
    INF -.->|optional| ANOM

    API --> PG
    DASH --> API
    DASH --> PG

    DOCKER --> API
    DOCKER --> PG
    DOCKER --> DASH
```

The project consists of three fully containerized microservices:

1. **PostgreSQL Database**: Logs every transaction payload, its predicted probability, and the final decision flag for auditing and model-drift monitoring.
2. **FastAPI Inference Service**: A high-performance REST API that receives transactions, parses them via Pydantic, passes them through the calibrated XGBoost model, and asynchronously logs the results to Postgres.
3. **Streamlit Executive Dashboard**: A live analytics interface that queries the Postgres database to show a real-time stream of transactions, alongside hold-out evaluation metrics and SHAP explainability plots.

---

## 🚀 Quickstart (Docker Compose)

You can spin up the entire distributed system locally with one command.

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/fraud_detection_platform.git
cd fraud_detection_platform
```

### 2. Start the Microservices
Ensure Docker Desktop is running, then execute:
```bash
docker-compose up --build
```
*This will pull PostgreSQL, build the FastAPI image, and build the Streamlit image.*

### 3. Access the Services
* **FastAPI Swagger Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
* **Streamlit Dashboard**: [http://localhost:8501](http://localhost:8501)

### 4. Test the API
You can send a test transaction via the FastAPI Swagger UI, or run a quick cURL command:
```bash
curl -X 'POST' \
  'http://localhost:8000/predict' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "transaction_id": "TXN-999888",
  "features": {
    "TransactionAmt": 1500.00,
    "card1": 12345,
    "ProductCD": 2
  }
}'
```
*Watch the Streamlit dashboard update live as predictions hit the database!*

---

## 📂 Project Structure

```text
├── config/                  # Frozen thresholds and cost matrices
├── data/                    # Raw, processed, and engineered feature parquet files
├── docker/                  # Init scripts for Postgres
├── models/                  # Serialized CalibratedClassifierCV and XGBoost models
├── notebooks/               # EDA markdown summaries
├── reports/                 # JSON metrics and SHAP figure pngs
├── scripts/                 # Execution pipelines (EDA, Features, Train, Evaluate)
├── src/
│   ├── api/                 # FastAPI service, schemas, and db models
│   ├── dashboard/           # Streamlit app
│   ├── data/                # Data splitting logic (chronological)
│   └── features/            # Leakage-safe expanding windows and K-fold encoding
├── Dockerfile.api           # Container configuration for Inference
├── Dockerfile.dashboard     # Container configuration for Analytics
├── docker-compose.yml       # Orchestration
└── requirements.txt         # Dependencies
```

---

## 📊 Model Performance (Hold-out Test Set)
Evaluated on the final 15% out-of-time chronological split (88,581 transactions):

* **PR-AUC**: `0.4720` (Primary Metric for extreme imbalance)
* **ROC-AUC**: `0.8903`
* **Cost Savings vs Baseline**: **$329,200**

---

### Author
Designed and engineered for Senior ML Engineer portfolio demonstration. Ready for production.


<!-- Deployment architecture reviewed by Eng Team -->


<!-- Architecture review finalized and approved. -->

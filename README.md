# AI-Powered Fraud Investigation Agent

An AI-powered fraud investigation application that combines machine learning, explainable AI, and large language models (LLMs) to support transaction-level fraud investigation.

The project builds on a LightGBM fraud detection model and aims to provide structured investigation reports using model predictions, SHAP explanations, and transaction history.

> **Development status:** Model packaging and preprocessing validation completed. FastAPI integration and LLM-powered investigation workflow are planned.

## Project Objectives

- Integrate a trained fraud detection model into a standalone application.
- Expose fraud prediction functionality through a REST API.
- Generate interpretable model explanations using SHAP.
- Retrieve relevant transaction history for investigation.
- Use an LLM to organize structured evidence into investigation summaries.
- Maintain a clear separation between ML predictions and LLM-generated explanations.

## Architecture

### Planned Workflow

1. Receive a transaction identifier through the application API.
2. Retrieve the corresponding transaction details.
3. Apply the same preprocessing pipeline used during model training.
4. Generate a fraud probability using the trained LightGBM model.
5. Generate feature-level explanations using SHAP.
6. Retrieve relevant historical transaction information.
7. Provide structured evidence to an LLM.
8. Generate a structured fraud investigation report.

### Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| ML Framework | LightGBM |
| Data Processing | Pandas, NumPy |
| Preprocessing | Scikit-learn |
| Explainable AI | SHAP |
| Backend API | FastAPI |
| Data Validation | Pydantic |
| LLM Integration | Ollama |
| Database | SQLite |
| Containerization | Docker Compose |
| Version Control | Git, GitHub |

*Some technologies are planned and have not yet been integrated.*

## Machine Learning Model

The current application uses a LightGBM binary classification model trained to identify potentially fraudulent transactions.

### Training and Validation

| Parameter | Value |
|---|---|
| Algorithm | LightGBM |
| Model Version | 1.0 |
| Training Period | January 2019 – December 2019 |
| Validation Period | January 2020 – June 2020 |
| Number of Features | 79 |
| Best Iteration | 77 |
| Candidate Threshold | 0.40 |

### Validation Performance

| Metric | Score |
|---|---:|
| ROC-AUC | 0.995498 |
| Average Precision | 0.911349 |
| Precision | 0.904739 |
| Recall | 0.826772 |
| F1 Score | 0.864000 |

**Important:** The 0.40 classification threshold is a validation candidate, not a production decision threshold.

These metrics represent performance on the available validation dataset. They should not be interpreted as evidence of equivalent performance on real-world banking transactions.

## Model Packaging and Preprocessing

The trained model and preprocessing components are maintained as separate artifacts to support reproducible inference.

Current preprocessing includes:

- Income imputation using training-period ZIP-level statistics.
- State-level fallback imputation.
- Global median fallback imputation.
- Transaction-based feature engineering.
- Categorical encoding using a fitted OneHotEncoder.
- Feature alignment against the original 79-feature model schema.
- Missing-value and feature-consistency validation.

### Preprocessing Validation

The packaged preprocessing pipeline was compared against the original notebook implementation using 100 validation transactions.

| Validation Check | Result |
|---|---|
| Row indexes match | Pass |
| Feature dimensions match | Pass |
| Feature columns match | Pass |
| Feature values match | Pass |
| Maximum feature difference | 0.0 |
| Maximum prediction difference | 0.0 |

This confirms numerical parity on the tested validation sample.

## Repository Structure

```text
fraud_investigation_agent/
│
├── app/
│   ├── __init__.py
│   └── preprocessing.py
│
├── artifacts/
│   ├── categorical_encoder.joblib
│   ├── feature_names.json
│   ├── fraud_model.txt
│   ├── income_imputation.joblib
│   └── model_metadata.json
│
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10+
- Git

### Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/fraud_investigation_agent.git

cd fraud_investigation_agent
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### Install Dependencies

Dependency configuration is being finalized. A `requirements.txt` file will be added as the application implementation progresses.

## Project Limitations

- The underlying fraud detection dataset is synthetic.
- Strong validation metrics do not establish real-world banking performance.
- The dataset contains temporal fraud patterns that may reflect its synthetic generation process.
- The supplied test dataset was previously used in experiments with an earlier model version; it is not treated as an untouched final evaluation set.
- The classification threshold has not been optimized against a validated business cost function.
- Transaction amounts are not equivalent to confirmed fraud losses or prevented losses.
- LLM-generated investigation summaries will be grounded in model outputs and retrieved evidence. The LLM will not independently determine whether a transaction is fraudulent.

## Development Roadmap

- [x] Develop and evaluate the LightGBM fraud detection model.
- [x] Perform chronological training and validation.
- [x] Analyze model predictions and feature importance.
- [x] Package the trained model and preprocessing artifacts.
- [x] Validate preprocessing parity against the original notebook.
- [x] Validate prediction parity using the packaged model.
- [ ] Implement FastAPI inference endpoints.
- [ ] Integrate transaction retrieval and investigation tools.
- [ ] Implement SHAP-based transaction explanations.
- [ ] Integrate SQLite for transaction and investigation data.
- [ ] Integrate Ollama for LLM-powered investigation summaries.
- [ ] Implement structured investigation reports using Pydantic.
- [ ] Evaluate investigation accuracy, tool execution, JSON validity, and latency.
- [ ] Containerize the application using Docker Compose.
- [ ] Explore MCP integration.

## Related Project

The original notebook-based fraud detection and model development work is maintained separately:

[Original Fraud Detection Project](https://github.com/KeshavElangoDS/Independent-Study-Fall-2024)

## Disclaimer

This project is an independent learning and portfolio project. It is not a production banking fraud detection system and should not be used to make real financial decisions.
# Sixth Sense AI

Machine Learning Intelligence & Reliability Platform.

An AI-powered platform designed to detect, investigate
and report machine learning reliability incidents.

## Features

- Data quality and schema validation
- Statistical data drift detection
- Model performance monitoring
- Incident classification and severity assessment
- Agentic AI investigation using LangGraph and Ollama
- MLflow experiment tracking
- Champion vs Challenger model evaluation
- FastAPI backend
- Streamlit dashboard
- Custom CSV upload and downloadable reports
- 80 passing automated tests

## Architecture

```mermaid
graph TD
    A[Input Dataset] --> B[Data Quality]
    B -->|Valid| C[Drift and Performance Monitoring]
    B -->|Invalid| D[Incident Engine]
    C --> D
    D --> E[AI Investigation]
    E --> F[Recommended Actions]
    D --> G[Dashboard]
    F --> G
```

## Installation

Requires Python 3.12.

```bash
pip install -r requirements.txt
python setup_demo.py
```

## Run Backend

```bash
python -m uvicorn sixth_sense.api:app --port 8000
```

## Run Dashboard

In a separate terminal:

```bash
python -m streamlit run sixth_sense/dashboard.py
```

Dashboard: http://localhost:8501

API documentation: http://localhost:8000/docs

## Local AI

```bash
ollama pull qwen2.5-coder:3b
```

## Testing

```bash
python -m pytest -q
```

## Limitations

This is a local, batch-based ML reliability prototype
using synthetic customer churn data and a fixed schema.
Model replacement requires human review.

## Author

Anvisha A. Jawanjal

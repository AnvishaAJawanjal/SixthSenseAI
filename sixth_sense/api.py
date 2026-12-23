import json
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from sixth_sense.investigation_agent import agent


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

Scenario = Literal[
    "healthy",
    "healthy_labeled",
    "drifted",
    "corrupted",
    "degraded_labeled"
]

app = FastAPI(
    title="Sixth Sense AI",
    version="1.0.0"
)


def read_report(filename):
    path = REPORTS / filename

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Report not available"
        )

    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/")
def health():
    return {
        "platform": "Sixth Sense AI",
        "status": "online"
    }


@app.get("/baseline")
def baseline():
    return read_report("baseline_metrics.json")


@app.get("/incidents")
def incidents():
    return read_report("incident_report.json")


@app.get("/incidents/{scenario}")
def incident(scenario: Scenario):
    report = incidents()

    if scenario not in report:
        raise HTTPException(404, "Scenario unavailable")

    return report[scenario]


@app.get("/retraining")
def retraining():
    return read_report("retraining_report.json")


@app.get("/investigations/{scenario}")
def get_investigation(scenario: Scenario):
    return read_report(f"agent_{scenario}.json")


@app.post("/investigations/{scenario}")
def run_investigation(scenario: Scenario):
    result = agent.invoke({
        "incident": incident(scenario)
    })

    (REPORTS / f"agent_{scenario}.json").write_text(
        json.dumps(result, indent=4),
        encoding="utf-8"
    )

    return result
import io
import joblib
import pandas as pd

from fastapi import Request
from starlette.concurrency import run_in_threadpool

from sixth_sense.data_quality import assess_quality
from sixth_sense.drift_detection import detect_drift
from sixth_sense.performance_monitor import monitor_performance
from sixth_sense.incident_engine import investigate


def analyze_csv(payload, include_ai):
    try:
        current = pd.read_csv(
            io.BytesIO(payload),
            nrows=5001
        )
    except (ValueError, UnicodeError):
        raise HTTPException(400, "Invalid CSV file")

    if len(current) > 5000:
        raise HTTPException(413, "Maximum 5000 rows allowed")

    reference = pd.read_csv(
        ROOT / "data/reference/reference.csv"
    )

    model = joblib.load(
        ROOT / "artifacts/churn_model.joblib"
    )

    baseline = read_report(
        "baseline_metrics.json"
    )["logistic_regression"]

    report = investigate(
        assess_quality(current),
        detect_drift(reference, current),
        monitor_performance(
            model, reference, current, baseline
        )
    )

    analysis = None

    if include_ai:
        result = agent.invoke({"incident": report})
        analysis = result["analysis"]

    return {
        "report": report,
        "analysis": analysis
    }


@app.post("/monitor")
async def monitor_csv(request: Request, include_ai: bool = False):
    payload = bytearray()

    async for chunk in request.stream():
        if len(payload) + len(chunk) > 2 * 1024 * 1024:
            raise HTTPException(413, "Maximum 2 MB allowed")

        payload.extend(chunk)

    if not payload:
        raise HTTPException(400, "Empty CSV upload")

    return await run_in_threadpool(
        analyze_csv, bytes(payload), include_ai
    )
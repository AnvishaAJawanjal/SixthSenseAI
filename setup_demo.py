import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent

directories = [
    "data/raw",
    "data/processed",
    "data/reference",
    "data/monitoring",
    "artifacts",
    "reports",
    "docs"
]

for directory in directories:
    (ROOT / directory).mkdir(parents=True, exist_ok=True)

if (ROOT / "artifacts/churn_model.joblib").exists():
    if "--rebuild" not in sys.argv:
        print("Existing model preserved. Use --rebuild to regenerate.")
        sys.exit(0)

modules = [
    "data_generator",
    "data_pipeline",
    "monitoring_data",
    "model",
    "evaluation",
    "data_quality",
    "drift_detection",
    "performance_monitor",
    "incident_engine",
    "experiment_tracker",
    "retraining"
]

for module in modules:
    print(f"\nRunning {module}...")

    subprocess.run(
        [sys.executable, "-m", f"sixth_sense.{module}"],
        cwd=ROOT,
        check=True
    )

print("\nSixth Sense AI demo initialized successfully!")
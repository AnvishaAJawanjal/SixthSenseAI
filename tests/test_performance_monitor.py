import pytest

from sixth_sense.data_generator import generate_customers
from sixth_sense.model import train_model
from sixth_sense.evaluation import evaluate_model
from sixth_sense.performance_monitor import monitor_performance


@pytest.fixture
def setup():
    model = train_model(generate_customers(1000, seed=42))
    reference = generate_customers(1000, seed=101)
    baseline = evaluate_model(model, reference)
    return model, reference, baseline


def test_healthy(setup):
    model, ref, baseline = setup
    result = monitor_performance(model, ref, ref.copy(), baseline)
    assert result["status"] == "NO_DEGRADATION_DETECTED"


def test_degradation(setup):
    model, ref, baseline = setup
    current = ref.copy()
    current["churned"] = 1 - current["churned"]
    result = monitor_performance(model, ref, current, baseline)
    assert result["status"] == "DEGRADATION_DETECTED"


def test_missing_labels(setup):
    model, ref, baseline = setup
    current = ref.drop(columns=["churned"])
    result = monitor_performance(model, ref, current, baseline)
    assert result["status"] == "LABELS_UNAVAILABLE"
    assert result["metrics"] is None


def test_corrupted_data(setup):
    model, ref, baseline = setup
    current = ref.copy()
    current.loc[0, "monthly_charges"] = -500
    result = monitor_performance(model, ref, current, baseline)
    assert result["status"] == "BLOCKED"


def test_small_sample(setup):
    model, ref, baseline = setup
    result = monitor_performance(model, ref, ref.head(10), baseline)
    assert result["status"] == "INCONCLUSIVE"


def test_prediction_stability(setup):
    model, ref, baseline = setup
    result = monitor_performance(model, ref, ref.copy(), baseline)
    assert result["prediction_monitor"]["prediction_shift"] is False


def test_single_class(setup):
    model, ref, baseline = setup
    current = ref.copy()
    current["churned"] = 0
    result = monitor_performance(model, ref, current, baseline)
    assert result["status"] == "INCONCLUSIVE"
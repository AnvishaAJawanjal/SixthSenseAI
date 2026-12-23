import io
import json
from unittest.mock import patch

from sixth_sense.incident_engine import investigate
from sixth_sense.investigation_agent import agent


def test_quality_failure():
    result = investigate({"status": "FAIL"}, {}, {})
    assert result["incident"] == "DATA_QUALITY_FAILURE"
    assert result["severity"] == "HIGH"


def test_drift():
    result = investigate(
        {"status": "PASS"},
        {
            "status": "DRIFT_DETECTED",
            "drifted_features": ["monthly_charges"]
        },
        {"status": "LABELS_UNAVAILABLE"}
    )
    assert result["incident"] == "DATA_DRIFT"


def test_degradation():
    result = investigate(
        {"status": "PASS"},
        {"status": "NO_DRIFT_DETECTED"},
        {
            "status": "DEGRADATION_DETECTED",
            "degraded_metrics": ["f1"]
        }
    )
    assert result["severity"] == "HIGH"


def sample_incident(severity):
    return {
        "severity": severity,
        "incident": "DATA_DRIFT",
        "recommended_actions": ["Review dataset"]
    }


def test_agent_routing():
    with patch("sixth_sense.investigation_agent.urlopen") as mock:
        result = agent.invoke({
            "incident": sample_incident("LOW")
        })
        assert result["analysis"]["source"] == "rule_based"
        mock.assert_not_called()


def test_ai_response():
    answer = {
        "summary": "Feature drift detected",
        "hypotheses": ["Customer behavior changed"],
        "next_checks": ["Review distribution"]
    }
    response = io.BytesIO(json.dumps({
        "response": json.dumps(answer)
    }).encode())

    with patch(
        "sixth_sense.investigation_agent.urlopen",
        return_value=response
    ):
        result = agent.invoke({
            "incident": sample_incident("MEDIUM")
        })
        assert result["analysis"]["source"] == "ollama"


def test_ai_fallback():
    with patch(
        "sixth_sense.investigation_agent.urlopen",
        side_effect=TimeoutError()
    ):
        result = agent.invoke({
            "incident": sample_incident("HIGH")
        })
        assert result["analysis"]["source"] == "rule_based"
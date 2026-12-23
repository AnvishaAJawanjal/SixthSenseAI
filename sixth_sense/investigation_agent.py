import json
import sys
from pathlib import Path
from typing import TypedDict, NotRequired
from urllib.request import Request, urlopen

from langgraph.graph import StateGraph, START, END


MODEL = "qwen2.5-coder:3b"


class IncidentState(TypedDict):
    incident: dict
    analysis: NotRequired[dict]


def triage(state):
    report = state["incident"]

    return {
        "analysis": {
            "source": "rule_based",
            "summary": report["incident"],
            "hypotheses": [],
            "next_checks": report["recommended_actions"]
        }
    }


def route(state):
    if state["incident"]["severity"] in ("HIGH", "MEDIUM"):
        return "investigate"
    return "finish"


def investigate(state):
    report = state["incident"]

    prompt = f"""
You are an ML reliability investigation agent.

Investigate this monitoring report:
{json.dumps(report)}

Use only the supplied evidence.
Clearly distinguish hypotheses from confirmed facts.
Do not invent metrics or claim retraining occurred.

Return JSON with:
summary: string
hypotheses: list of strings
next_checks: list of strings
"""

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.1,
            "num_predict": 350
        }
    }

    try:
        request = Request(
            "http://localhost:11434/api/generate",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}
        )

        with urlopen(request, timeout=180) as response:
            raw = json.load(response)

        answer = json.loads(raw["response"])

        if not isinstance(answer["summary"], str):
            raise ValueError("Invalid summary")

        for key in ["hypotheses", "next_checks"]:
            if not isinstance(answer[key], list):
                raise ValueError("Invalid AI response")
            if not all(isinstance(x, str) for x in answer[key]):
                raise ValueError("Invalid AI response")

        return {
            "analysis": {
                "source": "ollama",
                "summary": answer["summary"],
                "hypotheses": answer["hypotheses"],
                "next_checks": answer["next_checks"]
            }
        }

    except Exception as error:
        fallback = state["analysis"].copy()
        fallback["reason"] = str(error)
        return {"analysis": fallback}


workflow = StateGraph(IncidentState)

workflow.add_node("triage", triage)
workflow.add_node("investigate", investigate)

workflow.add_edge(START, "triage")

workflow.add_conditional_edges(
    "triage",
    route,
    {
        "investigate": "investigate",
        "finish": END
    }
)

workflow.add_edge("investigate", END)

agent = workflow.compile()


def main():
    root = Path(__file__).resolve().parents[1]

    reports = json.loads(
        (root / "reports/incident_report.json").read_text(
            encoding="utf-8"
        )
    )

    name = sys.argv[1] if len(sys.argv) > 1 else "drifted"

    result = agent.invoke({"incident": reports[name]})

    output = root / f"reports/agent_{name}.json"

    output.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8"
    )

    print(json.dumps(result["analysis"], indent=4))


if __name__ == "__main__":
    main()
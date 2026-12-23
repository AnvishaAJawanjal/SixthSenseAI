from sixth_sense.retraining import compare_models


BASELINE = {
    "f1": 0.60,
    "roc_auc": 0.75,
    "recall": 0.65
}


def test_improved_model():
    candidate = dict(BASELINE, f1=0.65)
    assert compare_models(BASELINE, candidate)["decision"] == "REVIEW_REQUIRED"


def test_unchanged_model():
    assert compare_models(BASELINE, BASELINE)["decision"] == "REJECTED"


def test_worse_model():
    candidate = dict(BASELINE, f1=0.50)
    assert compare_models(BASELINE, candidate)["decision"] == "REJECTED"


def test_auc_regression():
    candidate = dict(BASELINE, f1=0.65, roc_auc=0.70)
    assert compare_models(BASELINE, candidate)["decision"] == "REJECTED"


def test_recall_regression():
    candidate = dict(BASELINE, f1=0.65, recall=0.55)
    assert compare_models(BASELINE, candidate)["decision"] == "REJECTED"
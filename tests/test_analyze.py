import json

import pytest

from analyze import compute_metrics, load_predictions


def test_metrics_on_hand_built_example():
    # Hand-made predictions to check the formulas; these are not experimental results.
    truth = ["AGENT_ERROR", "AGENT_ERROR", "RUBRIC_ERROR", "TASK_ERROR", "NO_ERROR", "NO_ERROR"]
    preds = ["AGENT_ERROR", "RUBRIC_ERROR", "NO_ERROR", "TASK_ERROR", "NO_ERROR", "ABSTAIN"]
    m = compute_metrics(truth, preds, tokens=[10, 20, 30, None, 40, 50], latencies=[1, 1, 1, 1, 1, 1])
    assert m["accuracy"] == pytest.approx(3 / 6)
    assert m["per_category_accuracy"] == {"AGENT_ERROR": 0.5, "RUBRIC_ERROR": 0.0, "TASK_ERROR": 1.0, "NO_ERROR": 0.5}
    # valid task+rubric cases: 4; one predicted RUBRIC_ERROR
    assert m["false_repair_rate"] == pytest.approx(1 / 4)
    # defective cases: 2; one predicted NO_ERROR
    assert m["missed_repair_rate"] == pytest.approx(1 / 2)
    assert m["abstention_rate"] == pytest.approx(1 / 6)
    assert m["confusion_matrix"]["NO_ERROR"]["ABSTAIN"] == 1
    assert m["total_tokens"] == 150
    # F1: AGENT 2/3, RUBRIC 0, TASK 1, NO_ERROR 1/2 (one FP, one FN) -> mean 13/24
    assert m["macro_f1"] == pytest.approx(13 / 24)


def test_perfect_predictions():
    truth = ["AGENT_ERROR", "RUBRIC_ERROR", "TASK_ERROR", "NO_ERROR"]
    m = compute_metrics(truth, list(truth))
    assert m["accuracy"] == 1 and m["macro_f1"] == 1
    assert m["false_repair_rate"] == 0 and m["missed_repair_rate"] == 0


def test_load_predictions_keeps_latest_and_marks_errors(tmp_path):
    path = tmp_path / "p.jsonl"
    rows = [
        {"model": "m", "case_id": "A", "method": "single", "prediction": "NO_ERROR"},
        {"model": "m", "case_id": "A", "method": "single", "prediction": "TASK_ERROR"},
        {"model": "m", "case_id": "B", "method": "single", "error": "timeout"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    records = {r["case_id"]: r for r in load_predictions(str(path))}
    assert records["A"]["prediction"] == "TASK_ERROR"
    assert records["B"]["prediction"] == "INVALID"

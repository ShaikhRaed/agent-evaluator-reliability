import json
from collections import Counter

from evaluate import LABELS
from verifier import run_checks

cases = json.load(open("data/cases.json"))
dev_cases = json.load(open("data/dev_cases.json"))
REQUIRED = ["id", "domain", "difficulty", "source_data", "task", "rubric", "deliverable", "checks", "label", "explanation"]


def test_size_and_balance():
    assert len(cases) == 40
    assert Counter(c["label"] for c in cases) == {label: 10 for label in LABELS}


def test_each_domain_has_every_label():
    domains = {"invoice_reconciliation", "inventory", "budget", "scheduling", "data_reporting"}
    assert {c["domain"] for c in cases} == domains
    for domain in domains:
        labels = Counter(c["label"] for c in cases if c["domain"] == domain)
        assert labels == {label: 2 for label in LABELS}, domain


def test_both_difficulty_levels_present():
    assert set(c["difficulty"] for c in cases) == {"straightforward", "moderate"}


def test_required_fields_and_unique_ids():
    for case in cases + dev_cases:
        for field in REQUIRED:
            assert field in case and case[field] not in ("", [], None), (case.get("id"), field)
    ids = [c["id"] for c in cases + dev_cases]
    assert len(ids) == len(set(ids))


def test_dev_set_is_separate():
    eval_tasks = {c["task"] for c in cases}
    assert all(c["id"].startswith("DEV-") for c in dev_cases)
    assert not any(c["id"].startswith("DEV-") for c in cases)
    assert not any(c["task"] in eval_tasks for c in dev_cases)


def test_all_checks_run():
    # Only RPT-04's check is expected to fail: it references a column the task names but the data lacks.
    for case in cases + dev_cases:
        for item in run_checks(case["source_data"], case["checks"]):
            if isinstance(item["result"], str) and item["result"].startswith("could not be computed"):
                assert case["id"] == "RPT-04", (case["id"], item)

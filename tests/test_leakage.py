"""Ground-truth labels and explanations must never reach the evaluator."""

import json
import re

from evaluate import LABELS, METHODS, SYSTEM_PROMPT, build_messages, render_case
from verifier import format_evidence

cases = json.load(open("data/cases.json")) + json.load(open("data/dev_cases.json"))
LABEL_PATTERN = re.compile(r"agent[_ ]error|rubric[_ ]error|task[_ ]error|no[_ ]error|ground[_ ]truth", re.I)


def case_specific_text(case, method):
    """Everything in the prompt except the fixed instructions that define the labels."""
    messages = build_messages(case, method)
    return messages[1]["content"]


def test_system_prompt_is_identical_for_all_cases():
    for case in cases:
        assert build_messages(case, "single")[0]["content"] == SYSTEM_PROMPT


def test_no_label_or_explanation_in_case_text():
    for case in cases:
        for method in METHODS:
            text = case_specific_text(case, method)
            assert not LABEL_PATTERN.search(text), (case["id"], method, LABEL_PATTERN.search(text).group())
            assert case["explanation"] not in text
            assert '"label"' not in text and '"explanation"' not in text


def test_render_ignores_hidden_fields():
    case = dict(cases[0], label="SECRET_LABEL", explanation="SECRET_EXPLANATION", checks=[])
    text = render_case(case)
    assert "SECRET" not in text


def test_verifier_does_not_read_deliverable_or_rubric():
    for case in cases:
        changed = dict(case, deliverable="CHANGED", rubric=["CHANGED"], label="X", explanation="X")
        assert format_evidence(case["source_data"], case["checks"]) == \
            format_evidence(changed["source_data"], changed["checks"])


def test_check_specs_contain_no_label_hints():
    for case in cases:
        spec = json.dumps(case["checks"])
        assert not LABEL_PATTERN.search(spec), case["id"]
        for word in ["wrong", "incorrect", "mistake", "defect", "rubric", "deliverable"]:
            assert word not in spec.lower(), (case["id"], word)


def test_case_ids_do_not_encode_labels():
    for case in cases:
        assert not any(label.split("_")[0] in case["id"] for label in LABELS)

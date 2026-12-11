import json

from evaluate import ABSTAIN, INVALID, build_messages, majority_vote, parse_response, select_cases

cases = json.load(open("data/cases.json"))


def test_parse_valid_json():
    assert parse_response('{"label": "task_error", "explanation": "x"}') == ("TASK_ERROR", "x")


def test_parse_fallback_and_invalid():
    assert parse_response("I think this is RUBRIC_ERROR.")[0] == "RUBRIC_ERROR"
    assert parse_response("AGENT_ERROR or TASK_ERROR")[0] == INVALID
    assert parse_response('{"label": "MAYBE"}')[0] == INVALID
    assert parse_response("")[0] == INVALID


def test_majority_vote():
    assert majority_vote(["NO_ERROR", "NO_ERROR", "TASK_ERROR"]) == "NO_ERROR"
    assert majority_vote(["NO_ERROR", "AGENT_ERROR", "TASK_ERROR"]) == ABSTAIN
    assert majority_vote(["NO_ERROR", INVALID, INVALID]) == ABSTAIN
    assert majority_vote([INVALID, "TASK_ERROR", "TASK_ERROR"]) == "TASK_ERROR"


def test_only_verifier_prompt_has_evidence():
    case = cases[0]
    assert "Computed evidence" in build_messages(case, "verifier")[1]["content"]
    assert "Computed evidence" not in build_messages(case, "single")[1]["content"]
    assert build_messages(case, "single") == build_messages(case, "majority")


def test_subset_selection():
    assert [c["id"] for c in select_cases(cases, ids=["AP-01", "RPT-08"])] == ["AP-01", "RPT-08"]
    subset = select_cases(cases, limit=5, seed=0)
    assert len(subset) == 5 and subset == select_cases(cases, limit=5, seed=0)


def test_rendered_source_data_is_valid_json():
    from evaluate import render_source_data
    for case in cases:
        assert json.loads(render_source_data(case["source_data"])) == case["source_data"]


def test_parse_json_in_code_fence_or_with_extra_text():
    text = 'Here is my answer:\n```json\n{"label": "AGENT_ERROR", "explanation": "x"}\n```'
    assert parse_response(text) == ("AGENT_ERROR", "x")
    assert parse_response('{"label": "NO_ERROR", "explanation": "cut off')[0] == "NO_ERROR"


def test_only_local_endpoints_are_accepted(monkeypatch):
    import pytest
    from evaluate import load_settings
    monkeypatch.setenv("LLM_BASE_URL", "https://api.openai.com/v1")
    with pytest.raises(SystemExit):
        load_settings()
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    assert load_settings()["base_url"] == "http://127.0.0.1:11434/v1"


def test_majority_votes_use_different_seeds_and_results_are_separated_by_model():
    from evaluate import call_seed, results_dir
    seeds = {call_seed("AP-01", "majority", i) for i in range(3)}
    assert len(seeds) == 3 and call_seed("AP-01", "single", 0) not in seeds
    assert results_dir("qwen3:4b-instruct") != results_dir("qwen3:8b")
    assert ":" not in results_dir("qwen3:4b-instruct")

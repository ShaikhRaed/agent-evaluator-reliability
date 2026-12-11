import pytest

from verifier import format_evidence, run_checks, safe_eval


def test_safe_eval_arithmetic_and_comparisons():
    assert safe_eval("qty * price + 1", {"qty": 2, "price": 3.5}) == 8.0
    assert safe_eval("a < b <= c", {"a": 1, "b": 2, "c": 2}) is True
    assert safe_eval("x if flag else y", {"x": 1, "y": 2, "flag": False}) == 2
    assert safe_eval("weekday('2024-03-06')", {}) == "Wednesday"
    assert safe_eval("days_between('2024-05-01', '2024-05-08')", {}) == 7


def test_safe_eval_rejects_unsafe_code():
    with pytest.raises(ValueError):
        safe_eval("__import__('os')", {})
    with pytest.raises(ValueError):
        safe_eval("x.__class__", {"x": 1})
    with pytest.raises(NameError):
        safe_eval("missing_field + 1", {})


SOURCE = {
    "lines": [
        {"sku": "A", "qty": 2, "price": 10.0, "group": "x"},
        {"sku": "B", "qty": 1, "price": 5.0, "group": "y"},
        {"sku": "A", "qty": 3, "price": 10.0, "group": "x"},
    ],
    "busy": [
        {"person": "P", "start": "09:00", "end": "10:00"},
        {"person": "Q", "start": "10:30", "end": "11:00"},
    ],
    "layers": [
        {"date": "2024-02-01", "qty": 5, "cost": 2.0},
        {"date": "2024-01-01", "qty": 5, "cost": 1.0},
    ],
    "tasks": [
        {"id": "A", "d": 2, "pre": []},
        {"id": "B", "d": 3, "pre": ["A"]},
        {"id": "C", "d": 1, "pre": ["A"]},
    ],
}


def result(check):
    return run_checks(SOURCE, [dict(check, name="r", description="d")])[0]["result"]


def test_aggregation_ops():
    assert result({"op": "sum", "table": "lines", "expr": "qty * price"}) == 55.0
    assert result({"op": "count", "table": "lines", "where": "group == 'x'"}) == 2
    assert result({"op": "group", "table": "lines", "by": "group", "expr": "qty"}) == {"x": 5, "y": 1}
    assert result({"op": "distinct", "table": "lines", "expr": "sku"})["count"] == 2
    assert result({"op": "stats", "table": "lines", "expr": "qty"})["median"] == 2


def test_domain_ops():
    dupes = result({"op": "duplicates", "table": "lines", "keys": ["sku"]})
    assert len(dupes) == 1 and dupes[0]["key"] == {"sku": "A"}
    slots = result({"op": "free_slots", "table": "busy", "people": ["P", "Q"],
                    "window_start": "09:00", "window_end": "12:00", "duration_minutes": 30})
    assert slots == ["10:00-10:30", "11:00-11:30", "11:30-12:00"]
    fifo = result({"op": "fifo", "table": "layers", "order_by": "date", "qty": "qty", "cost": "cost", "units": 7})
    assert fifo["cost_of_units_taken"] == 9.0 and fifo["remaining_value"] == 6.0
    path = result({"op": "critical_path", "table": "tasks", "id": "id", "duration": "d", "predecessors": "pre"})
    assert path["earliest_finish"] == 5 and path["longest_path"] == ["A", "B"]


def test_overlaps_ignores_back_to_back():
    source = {"m": [
        {"id": 1, "room": "R", "start": "09:00", "end": "10:00"},
        {"id": 2, "room": "R", "start": "10:00", "end": "11:00"},
        {"id": 3, "room": "R", "start": "10:30", "end": "10:45"},
    ]}
    pairs = run_checks(source, [{"name": "o", "description": "d", "op": "overlaps", "table": "m",
                                 "group_by": "room", "start": "start", "end": "end", "id": "id"}])[0]["result"]
    assert pairs == [{"room": "R", "ids": [2, 3]}]


def test_failed_check_is_reported_not_raised():
    out = result({"op": "count", "table": "lines", "where": "no_such_field == 1"})
    assert out.startswith("could not be computed")


def test_evidence_contains_no_verdict_language():
    text = format_evidence(SOURCE, [{"name": "total", "description": "sum", "op": "sum",
                                     "table": "lines", "expr": "qty"}])
    for word in ["AGENT_ERROR", "RUBRIC_ERROR", "TASK_ERROR", "NO_ERROR", "correct", "incorrect"]:
        assert word.lower() not in text.lower()


def test_profile_column_types():
    from verifier import profile_column
    assert profile_column([3, 1, None]) == "numeric, min 1, max 3; 1 missing"
    assert profile_column(["2024-06-02", "2024-06-01"]) == "dates, earliest 2024-06-01, latest 2024-06-02, 2 distinct"
    assert profile_column(["USD", "EUR", "USD"]) == "values: EUR, USD"
    assert profile_column(["x%d" % i for i in range(20)]) == "20 distinct text values"
    assert profile_column([["A"], []]) == "nested values"


def test_profile_is_applied_to_every_table_column():
    text = format_evidence(SOURCE, [])
    for column in ["sku", "qty", "price", "group", "person", "start", "end", "date", "cost", "id", "d", "pre"]:
        assert "    %s: " % column in text

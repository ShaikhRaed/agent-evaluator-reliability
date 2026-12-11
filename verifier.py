"""Deterministic evidence for the evaluator.

Each case has a list of "checks" describing quantities the task asks for
(written from the task text, using the same check types for every case in a
domain). This module runs those checks on the case's source data with plain
Python and formats the results as evidence.

The verifier never reads the deliverable, the rubric, or the label, and it
never states a verdict. It only reports values computed from the source data.

Usage for manual auditing:
    python verifier.py --case AP-01
    python verifier.py --all
"""

import argparse
import ast
import json
import re
import statistics
from datetime import date, datetime, timedelta, timezone

# ---------------------------------------------------------------------------
# A tiny, safe expression evaluator used for filters and derived columns.
# Supports arithmetic, comparisons, and/or/not, "x if c else y", and a few
# whitelisted functions. Anything else raises ValueError.
# ---------------------------------------------------------------------------


def _minutes(hhmm):
    hours, minutes = hhmm.split(":")
    return int(hours) * 60 + int(minutes)


def _weekday(iso_date):
    return date.fromisoformat(iso_date).strftime("%A")


def _days_between(start_iso, end_iso):
    return (date.fromisoformat(end_iso) - date.fromisoformat(start_iso)).days


SAFE_FUNCTIONS = {
    "round": round,
    "abs": abs,
    "min": min,
    "max": max,
    "minutes": _minutes,
    "weekday": _weekday,
    "days_between": _days_between,
}

_BINARY_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
}
_COMPARE_OPS = {
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


def safe_eval(expression, names):
    """Evaluate a small arithmetic/boolean expression with the given names."""
    tree = ast.parse(expression, mode="eval")
    return _eval_node(tree.body, names)


def _eval_node(node, names):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in names:
            raise NameError("unknown name in expression: " + node.id)
        return names[node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        return [_eval_node(item, names) for item in node.elts]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        return _BINARY_OPS[type(node.op)](_eval_node(node.left, names), _eval_node(node.right, names))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_node(node.operand, names)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _eval_node(node.operand, names)
    if isinstance(node, ast.BoolOp):
        values = (_eval_node(value, names) for value in node.values)
        return all(values) if isinstance(node.op, ast.And) else any(values)
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, names)
        for op, comparator in zip(node.ops, node.comparators):
            if type(op) not in _COMPARE_OPS:
                raise ValueError("unsupported comparison")
            right = _eval_node(comparator, names)
            if not _COMPARE_OPS[type(op)](left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        if _eval_node(node.test, names):
            return _eval_node(node.body, names)
        return _eval_node(node.orelse, names)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in SAFE_FUNCTIONS:
        args = [_eval_node(arg, names) for arg in node.args]
        return SAFE_FUNCTIONS[node.func.id](*args)
    raise ValueError("unsupported expression element: " + type(node).__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _table(source, name):
    if name not in source:
        raise KeyError("table not found in source data: " + name)
    return source[name]


def _names(row, results):
    """Row fields, plus earlier scalar results so expressions can refer to them."""
    names = {key: value for key, value in results.items() if isinstance(value, (int, float))}
    names.update(row)
    return names


def _filter(rows, where, results):
    if not where:
        return list(rows)
    kept = []
    for row in rows:
        try:
            if safe_eval(where, _names(row, results)):
                kept.append(row)
        except TypeError:
            # Comparisons involving missing (None) values exclude the row.
            continue
    return kept


def _row_values(rows, expr, results):
    return [safe_eval(expr, _names(row, results)) for row in rows]


def _clean(value):
    """Round floats to remove binary noise such as 0.30000000000000004."""
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean(item) for item in value]
    return value


def _hhmm(total_minutes):
    return "%02d:%02d" % (total_minutes // 60, total_minutes % 60)


# ---------------------------------------------------------------------------
# Check types
# ---------------------------------------------------------------------------


def op_value(source, check, results):
    value = source
    for part in check["path"].split("."):
        value = value[part]
    return value


def op_compute(source, check, results):
    return safe_eval(check["expr"], results)


def op_sum(source, check, results):
    rows = _filter(_table(source, check["table"]), check.get("where"), results)
    return sum(_row_values(rows, check["expr"], results))


def op_count(source, check, results):
    return len(_filter(_table(source, check["table"]), check.get("where"), results))


def op_stats(source, check, results):
    rows = _filter(_table(source, check["table"]), check.get("where"), results)
    values = [v for v in _row_values(rows, check["expr"], results) if v is not None]
    return {
        "count": len(values),
        "sum": sum(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def op_distinct(source, check, results):
    rows = _filter(_table(source, check["table"]), check.get("where"), results)
    values = sorted(set(v for v in _row_values(rows, check["expr"], results) if v is not None))
    return {"count": len(values), "min": values[0] if values else None,
            "max": values[-1] if values else None, "values": values}


def op_group(source, check, results):
    rows = _filter(_table(source, check["table"]), check.get("where"), results)
    groups = {}
    for row in rows:
        key = safe_eval(check["by"], _names(row, results))
        value = safe_eval(check.get("expr", "1"), _names(row, results))
        if value is None:
            continue
        groups.setdefault(key, []).append(value)
    agg = check.get("agg", "sum")
    output = {}
    for key in sorted(groups):
        values = groups[key]
        if agg == "sum":
            output[key] = sum(values)
        elif agg == "count":
            output[key] = len(values)
        elif agg == "mean":
            output[key] = round(statistics.mean(values), 4)
        else:
            raise ValueError("unknown aggregation: " + agg)
    return output


def op_rows(source, check, results):
    """Return rows from one table, or several tables joined on a key field.

    When joining, each field is prefixed with its table name, e.g. po_qty.
    """
    if "tables" in check:
        key = check["on"]
        joined = {}
        for name in check["tables"]:
            for row in _table(source, name):
                merged = joined.setdefault(row[key], {key: row[key]})
                for field, value in row.items():
                    if field != key:
                        merged[name + "_" + field] = value
        rows = list(joined.values())
    else:
        rows = [dict(row) for row in _table(source, check["table"])]
    rows = _filter(rows, check.get("where"), results)
    for row in rows:
        for column, expr in check.get("columns", {}).items():
            try:
                row[column] = safe_eval(expr, _names(row, results))
            except TypeError:
                row[column] = None
    if check.get("fields"):
        wanted = check["fields"] + list(check.get("columns", {}))
        rows = [{field: row.get(field) for field in wanted} for row in rows]
    return rows


def op_duplicates(source, check, results):
    groups = {}
    for row in _table(source, check["table"]):
        key = tuple(row.get(field) for field in check["keys"])
        groups.setdefault(key, []).append(row)
    return [
        {"key": dict(zip(check["keys"], key)), "rows": rows}
        for key, rows in groups.items()
        if len(rows) > 1
    ]


def op_overlaps(source, check, results):
    """Pairs of intervals in the same group that overlap (touching ends do not count)."""
    rows = _table(source, check["table"])
    start, end, ident, group = check["start"], check["end"], check["id"], check["group_by"]
    pairs = []
    for i, first in enumerate(rows):
        for second in rows[i + 1:]:
            if first[group] != second[group]:
                continue
            if first[start] < second[end] and second[start] < first[end]:
                pairs.append({group: first[group], "ids": [first[ident], second[ident]]})
    return pairs


def op_free_slots(source, check, results):
    """Start times where every listed person is free for the full duration."""
    busy = _table(source, check["table"])
    people = check["people"]
    window_start = _minutes(check["window_start"])
    window_end = _minutes(check["window_end"])
    duration = check["duration_minutes"]
    step = check.get("step_minutes", 30)
    slots = []
    start = window_start
    while start + duration <= window_end:
        end = start + duration
        clash = any(
            block["person"] in people
            and _minutes(block["start"]) < end
            and start < _minutes(block["end"])
            for block in busy
        )
        if not clash:
            slots.append(_hhmm(start) + "-" + _hhmm(end))
        start += step
    return slots


def op_fifo(source, check, results):
    """Cost of the first `units` units taken from layers in order, and what remains."""
    layers = sorted(_table(source, check["table"]), key=lambda row: row[check["order_by"]])
    to_take = check["units"]
    cost_taken = 0.0
    remaining_units = 0
    remaining_value = 0.0
    for layer in layers:
        qty, unit_cost = layer[check["qty"]], layer[check["cost"]]
        taken = min(qty, to_take)
        to_take -= taken
        cost_taken += taken * unit_cost
        remaining_units += qty - taken
        remaining_value += (qty - taken) * unit_cost
    return {"units_taken": check["units"] - to_take, "cost_of_units_taken": cost_taken,
            "remaining_units": remaining_units, "remaining_value": remaining_value}


def op_critical_path(source, check, results):
    tasks = {row[check["id"]]: row for row in _table(source, check["table"])}
    finish = {}
    via = {}

    def finish_time(task_id):
        if task_id not in finish:
            preds = tasks[task_id][check["predecessors"]]
            start = 0
            via[task_id] = None
            for pred in preds:
                if finish_time(pred) > start:
                    start = finish_time(pred)
                    via[task_id] = pred
            finish[task_id] = start + tasks[task_id][check["duration"]]
        return finish[task_id]

    last = max(tasks, key=finish_time)
    path = []
    node = last
    while node is not None:
        path.append(node)
        node = via[node]
    return {"earliest_finish": finish[last], "longest_path": list(reversed(path)),
            "finish_by_task": {key: finish[key] for key in sorted(finish)}}


def op_tz_convert(source, check, results):
    local = datetime.fromisoformat(check["datetime"])
    origin = local.replace(tzinfo=timezone(timedelta(hours=check["from_offset_hours"])))
    converted = []
    for row in _table(source, check["table"]):
        target = origin.astimezone(timezone(timedelta(hours=row[check["offset_field"]])))
        converted.append({"location": row[check["name_field"]],
                          "local_time": target.strftime("%Y-%m-%d %H:%M (%A)")})
    return converted


OPERATIONS = {
    "value": op_value,
    "compute": op_compute,
    "sum": op_sum,
    "count": op_count,
    "stats": op_stats,
    "distinct": op_distinct,
    "group": op_group,
    "rows": op_rows,
    "duplicates": op_duplicates,
    "overlaps": op_overlaps,
    "free_slots": op_free_slots,
    "fifo": op_fifo,
    "critical_path": op_critical_path,
    "tz_convert": op_tz_convert,
}


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------


def run_checks(source_data, checks):
    """Run every check in order. Returns a list of {name, description, result}."""
    results = {}
    evidence = []
    for check in checks:
        try:
            result = _clean(OPERATIONS[check["op"]](source_data, check, results))
        except Exception as exc:  # report the failure as evidence rather than crash
            result = "could not be computed (" + type(exc).__name__ + ": " + str(exc) + ")"
        results[check["name"]] = result
        evidence.append({"name": check["name"], "description": check["description"], "result": result})
    return evidence


MAX_LISTED_VALUES = 12


def profile_column(values):
    """Label-blind summary of one column, applied identically to every case.

    Numbers -> min/max; ISO dates (YYYY-MM-DD...) -> earliest/latest and number of distinct dates;
    other text -> the distinct values (or just their count if there are many). Missing values are counted.
    """
    present = [v for v in values if v is not None]
    missing = len(values) - len(present)
    suffix = "; %d missing" % missing if missing else ""
    if not present:
        return "all missing"
    if any(isinstance(v, (list, dict)) for v in present):
        return "nested values" + suffix
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in present):
        return "numeric, min %s, max %s%s" % (min(present), max(present), suffix)
    distinct = sorted(set(str(v) for v in present))
    if all(re.match(r"^\d{4}-\d{2}-\d{2}", v) for v in distinct):
        return "dates, earliest %s, latest %s, %d distinct%s" % (distinct[0], distinct[-1], len(distinct), suffix)
    if len(distinct) <= MAX_LISTED_VALUES:
        return "values: %s%s" % (", ".join(distinct), suffix)
    return "%d distinct text values%s" % (len(distinct), suffix)


def describe_schema(source_data):
    """List the tables and fields in the source data, with an automatic profile of each column."""
    lines = []
    for key, value in source_data.items():
        if isinstance(value, list) and value and isinstance(value[0], dict):
            columns = []
            for row in value:
                for column in row:
                    if column not in columns:
                        columns.append(column)
            lines.append("- table '%s': %d rows" % (key, len(value)))
            for column in columns:
                lines.append("    %s: %s" % (column, profile_column([row.get(column) for row in value])))
        elif isinstance(value, dict):
            lines.append("- record '%s': fields: %s" % (key, ", ".join(value)))
        else:
            lines.append("- value '%s'" % key)
    return "\n".join(lines)


def format_evidence(source_data, checks):
    """Evidence text inserted into the verifier-assisted prompt."""
    lines = ["Source data profile (automatic, same for every case):", describe_schema(source_data), "", "Computed values:"]
    for item in run_checks(source_data, checks):
        lines.append("- %s: %s" % (item["name"], item["description"]))
        lines.append("  result: " + json.dumps(item["result"]))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Print verifier evidence for manual auditing.")
    parser.add_argument("--cases", default="data/cases.json")
    parser.add_argument("--case", help="case id to print")
    parser.add_argument("--all", action="store_true", help="print evidence for every case")
    args = parser.parse_args()
    with open(args.cases) as handle:
        cases = json.load(handle)
    for case in cases:
        if args.all or case["id"] == args.case:
            print("=" * 70)
            print(case["id"], "|", case["domain"])
            print(format_evidence(case["source_data"], case["checks"]))


if __name__ == "__main__":
    main()

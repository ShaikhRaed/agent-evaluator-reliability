"""Run the three evaluator approaches on the dataset with a local model (Ollama).

Approaches (all use the same model, set by LLM_MODEL):
  single    - one LLM judgment
  majority  - three independent LLM judgments; majority vote, ABSTAIN if no label gets 2+ votes
  verifier  - one LLM judgment with deterministic evidence from verifier.py added to the prompt

The model is called through an OpenAI-compatible endpoint (default: Ollama at
http://localhost:11434/v1). Only local endpoints are accepted, so no paid API can be called.

Examples:
  python evaluate.py --dry-run                         # offline: writes prompts, no model calls
  python evaluate.py --demo                            # live: all methods on one dev case, printed in full
  python evaluate.py --limit 4                         # pilot: 4 cases x 3 methods
  python evaluate.py                                   # full run: 40 cases x 3 methods

Ground-truth labels and explanations are never included in prompts.
"""

import argparse
import json
import os
import random
import re
import time
import zlib
from collections import Counter
from datetime import datetime, timezone
from urllib.parse import urlparse
from urllib.request import urlopen

from verifier import format_evidence

LABELS = ["AGENT_ERROR", "RUBRIC_ERROR", "TASK_ERROR", "NO_ERROR"]
ABSTAIN = "ABSTAIN"
INVALID = "INVALID"  # the model's reply could not be parsed into a label
METHODS = ["single", "majority", "verifier"]
MAJORITY_VOTES = 3

# Only these fields of a case are ever shown to the evaluator.
VISIBLE_FIELDS = ["source_data", "task", "rubric", "deliverable"]

SYSTEM_PROMPT = """You are reviewing the result of an AI agent that completed a workplace task.
You will see the source data, the task instructions, the grading rubric, and the agent's deliverable.
Decide which ONE of the following labels best describes the case:

AGENT_ERROR: The task and rubric are both valid, but the deliverable does not correctly complete the task.
RUBRIC_ERROR: The task is valid, but the rubric is wrong: it states an incorrect expected result, or it contradicts or adds to the task's requirements.
TASK_ERROR: The task itself is defective: it is contradictory, impossible to satisfy, or inconsistent with the source data (for example, it refers to data that does not exist or describes the data incorrectly).
NO_ERROR: The task and rubric are valid and the deliverable satisfies the rubric.

If more than one problem is present, report the root cause using this priority: TASK_ERROR, then RUBRIC_ERROR, then AGENT_ERROR.

Respond with only a JSON object of the form:
{"label": "<one of AGENT_ERROR, RUBRIC_ERROR, TASK_ERROR, NO_ERROR>", "explanation": "<two to four sentences>"}"""

EVIDENCE_NOTE = """The section "Computed evidence" was produced by a deterministic Python script that read only the source data.
It did not read the rubric or the deliverable and does not judge them. Use it as factual evidence, but make your own decision."""


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def load_cases(path):
    with open(path) as handle:
        return json.load(handle)


def render_source_data(source_data):
    """JSON with one table row per line, which is easier to read than fully indented JSON."""
    parts = []
    for key, value in source_data.items():
        if isinstance(value, list):
            rows = ",\n".join("    " + json.dumps(row) for row in value)
            parts.append('  "%s": [\n%s\n  ]' % (key, rows))
        else:
            parts.append('  "%s": %s' % (key, json.dumps(value)))
    return "{\n" + ",\n".join(parts) + "\n}"


def render_case(case):
    """Text shown to the evaluator. Uses only VISIBLE_FIELDS."""
    visible = {field: case[field] for field in VISIBLE_FIELDS}
    rubric = "\n".join("%d. %s" % (i + 1, item) for i, item in enumerate(visible["rubric"]))
    return (
        "## Source data\n" + render_source_data(visible["source_data"]) + "\n\n"
        "## Task\n" + visible["task"] + "\n\n"
        "## Rubric\n" + rubric + "\n\n"
        "## Deliverable\n" + visible["deliverable"]
    )


def build_messages(case, method):
    if method == "verifier":
        system = SYSTEM_PROMPT + "\n\n" + EVIDENCE_NOTE
        evidence = format_evidence(case["source_data"], case["checks"])
        user = render_case(case) + "\n\n## Computed evidence\n" + evidence
    else:
        system = SYSTEM_PROMPT
        user = render_case(case)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def load_settings():
    """Read model settings from the environment (.env is loaded by main)."""
    settings = {
        "base_url": os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
        "model": os.getenv("LLM_MODEL", "qwen3:4b-instruct"),
        "temperature": float(os.getenv("LLM_TEMPERATURE", "0.7")),
        "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "400")),
        "timeout_s": float(os.getenv("LLM_TIMEOUT", "180")),
        # Ollama maps reasoning_effort "none" to think=false; models without thinking ignore it.
        "reasoning_effort": os.getenv("LLM_REASONING_EFFORT", "none"),
        "seed": "crc32(case_id|method|call_index)",
    }
    host = urlparse(settings["base_url"]).hostname
    if host not in LOCAL_HOSTS:
        raise SystemExit("LLM_BASE_URL must point to a local server (localhost); got %s. "
                         "This project only runs local models." % settings["base_url"])
    return settings


def model_slug(model):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


def results_dir(model):
    return os.path.join("results", model_slug(model))


def describe_local_model(settings):
    """Exact model version from Ollama's native API (digest, quantization). None if unavailable."""
    root = settings["base_url"].rstrip("/")
    root = root[:-3] if root.endswith("/v1") else root
    info = {}
    try:
        with urlopen(root + "/api/version", timeout=5) as response:
            info["ollama_version"] = json.load(response).get("version")
        with urlopen(root + "/api/tags", timeout=5) as response:
            for entry in json.load(response).get("models", []):
                if entry.get("name") == settings["model"] or entry.get("model") == settings["model"]:
                    info["digest"] = entry.get("digest")
                    info["details"] = entry.get("details")
    except Exception as exc:
        info["error"] = "could not query Ollama: %s" % exc
    return info


# ---------------------------------------------------------------------------
# Model calls and parsing
# ---------------------------------------------------------------------------


def parse_response(text):
    """Return (label, explanation). Label is INVALID if no single valid label is found."""
    text = text or ""
    candidates = [text]
    match = re.search(r"\{.*\}", text, re.S)  # JSON inside code fences or extra text
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            data = json.loads(candidate)
            label = str(data.get("label", "")).strip().upper()
            if label in LABELS:
                return label, str(data.get("explanation", "")).strip()
        except (ValueError, AttributeError):
            pass
    found = set(re.findall(r"\b(AGENT_ERROR|RUBRIC_ERROR|TASK_ERROR|NO_ERROR)\b", text))
    if len(found) == 1:
        return found.pop(), text.strip()
    return INVALID, text.strip()


def majority_vote(labels):
    """Label with at least 2 of 3 votes, otherwise ABSTAIN. INVALID votes never win."""
    counts = Counter(label for label in labels if label in LABELS)
    if counts:
        label, votes = counts.most_common(1)[0]
        if votes > len(labels) / 2:
            return label
    return ABSTAIN


def call_seed(case_id, method, call_index):
    """Fixed per call for reproducibility, but different across calls so majority votes are independent."""
    return zlib.crc32(("%s|%s|%d" % (case_id, method, call_index)).encode())


def call_model(client, settings, messages, seed, max_retries=3):
    """One chat completion. Returns label, explanation, raw text, tokens and latency.

    Timeouts and connection errors are retried; if all attempts fail the exception is raised
    and the caller records the case/method as an error (counted as INVALID in analysis).
    """
    kwargs = {
        "model": settings["model"],
        "messages": messages,
        "response_format": {"type": "json_object"},
        "temperature": settings["temperature"],
        "max_tokens": settings["max_tokens"],
        "seed": seed,
        "extra_body": {"reasoning_effort": settings["reasoning_effort"]},
    }
    for attempt in range(max_retries):
        try:
            start = time.perf_counter()
            response = client.chat.completions.create(**kwargs)
            latency = time.perf_counter() - start
            text = response.choices[0].message.content or ""
            label, explanation = parse_response(text)
            usage = response.usage
            return {
                "label": label,
                "explanation": explanation,
                "raw": text if label == INVALID else None,
                "finish_reason": response.choices[0].finish_reason,
                "prompt_tokens": usage.prompt_tokens if usage else None,
                "completion_tokens": usage.completion_tokens if usage else None,
                "total_tokens": usage.total_tokens if usage else None,
                "latency_s": round(latency, 3),
            }
        except Exception as exc:
            if attempt == max_retries - 1:
                raise
            print("  model error (%s: %s); retrying..." % (type(exc).__name__, str(exc)[:100]))
            time.sleep(2 ** attempt * 2)


def evaluate_case(client, settings, case, method):
    """Run one method on one case and return a result record."""
    messages = build_messages(case, method)
    n_calls = MAJORITY_VOTES if method == "majority" else 1
    calls = [call_model(client, settings, messages, call_seed(case["id"], method, i)) for i in range(n_calls)]
    if method == "majority":
        prediction = majority_vote([call["label"] for call in calls])
        explanation = " | ".join(call["explanation"] for call in calls)
    else:
        prediction = calls[0]["label"]
        explanation = calls[0]["explanation"]

    def total(field):
        values = [call[field] for call in calls if call[field] is not None]
        return sum(values) if values else None

    return {
        "case_id": case["id"],
        "method": method,
        "model": settings["model"],
        "prediction": prediction,
        "explanation": explanation,
        "votes": [call["label"] for call in calls] if method == "majority" else None,
        "raw_invalid": [call["raw"] for call in calls if call["raw"] is not None] or None,
        "finish_reasons": [call["finish_reason"] for call in calls],
        "n_calls": n_calls,
        "prompt_tokens": total("prompt_tokens"),
        "completion_tokens": total("completion_tokens"),
        "total_tokens": total("total_tokens"),
        "latency_s": round(total("latency_s"), 3),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def select_cases(cases, ids=None, limit=None, seed=0):
    if ids:
        wanted = set(ids)
        return [case for case in cases if case["id"] in wanted]
    if limit:
        shuffled = list(cases)
        random.Random(seed).shuffle(shuffled)  # avoid taking only one domain
        return shuffled[:limit]
    return list(cases)


def completed_pairs(path, model):
    done = set()
    if os.path.exists(path):
        with open(path) as handle:
            for line in handle:
                record = json.loads(line)
                if record.get("model") == model and not record.get("error"):
                    done.add((record["case_id"], record["method"]))
    return done


def dry_run(cases, methods, output_path, show_prompt=False):
    """Offline mode: build every prompt and write it to a file. No model is contacted."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    n_calls = 0
    estimated_tokens = 0
    with open(output_path, "w") as handle:
        for case in cases:
            for method in methods:
                messages = build_messages(case, method)
                calls = MAJORITY_VOTES if method == "majority" else 1
                tokens = sum(len(m["content"]) for m in messages) // 4  # rough estimate
                n_calls += calls
                estimated_tokens += tokens * calls
                handle.write(json.dumps({"case_id": case["id"], "method": method,
                                         "estimated_prompt_tokens": tokens,
                                         "messages": messages}) + "\n")
                if show_prompt:
                    print("=" * 70 + "\n%s | %s\n" % (case["id"], method) + "-" * 70)
                    print(messages[1]["content"])
    print("Dry run: no model calls were made.")
    print("Cases: %d | methods: %s" % (len(cases), ", ".join(methods)))
    print("A live run would make %d model calls with roughly %d prompt tokens in total"
          % (n_calls, estimated_tokens))
    print("(estimate = characters / 4; completion tokens not included).")
    print("Prompts written to " + output_path)


def print_demo_record(record):
    print("-" * 70)
    print("%s | method: %s" % (record["case_id"], record["method"]))
    if record.get("error"):
        print("ERROR: " + record["error"])
        return
    print("prediction: %s%s" % (record["prediction"],
                                "   votes: %s" % record["votes"] if record.get("votes") else ""))
    print("explanation: " + record["explanation"])
    print("tokens: %s prompt + %s completion | latency: %.2f s | calls: %d"
          % (record["prompt_tokens"], record["completion_tokens"], record["latency_s"], record["n_calls"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", help="default: data/cases.json (data/dev_cases.json with --demo)")
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--limit", type=int, help="evaluate only N cases (seeded shuffle)")
    parser.add_argument("--ids", nargs="+", help="evaluate only these case ids")
    parser.add_argument("--seed", type=int, default=0, help="seed for --limit case selection")
    parser.add_argument("--output", help="default: results/<model>/predictions.jsonl (dev set: dev_cases_predictions.jsonl)")
    parser.add_argument("--dry-run", action="store_true", help="offline: write prompts only; no model calls")
    parser.add_argument("--demo", action="store_true",
                        help="run one dev case (default DEV-02) and print each result in full")
    args = parser.parse_args()

    from dotenv import load_dotenv
    load_dotenv()

    dataset = args.dataset or ("data/dev_cases.json" if args.demo else "data/cases.json")
    ids = args.ids or (["DEV-02"] if args.demo and not args.limit else None)
    cases = select_cases(load_cases(dataset), ids, args.limit, args.seed)
    if not cases:
        raise SystemExit("No cases selected.")

    if args.dry_run:
        dry_run(cases, args.methods, "results/dry_run_prompts.jsonl", show_prompt=args.demo)
        return

    settings = load_settings()
    out_dir = results_dir(settings["model"])
    if args.demo:
        default_name = "demo_predictions.jsonl"
    elif os.path.basename(dataset) == "cases.json":
        default_name = "predictions.jsonl"
    else:  # e.g. data/dev_cases.json -> dev_cases_predictions.jsonl, kept apart from the final evaluation
        default_name = os.path.splitext(os.path.basename(dataset))[0] + "_predictions.jsonl"
    output = args.output or os.path.join(out_dir, default_name)
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)

    model_info = describe_local_model(settings)
    run_info = {"settings": settings, "model_info": model_info, "dataset": dataset,
                "started": datetime.now(timezone.utc).isoformat()}
    with open(os.path.join(out_dir, "run_info.jsonl"), "a") as handle:
        handle.write(json.dumps(run_info) + "\n")
    print("Model: %s | digest: %s | Ollama: %s" % (settings["model"], model_info.get("digest"),
                                                   model_info.get("ollama_version")))
    print("Settings: temperature=%(temperature)s max_tokens=%(max_tokens)s timeout=%(timeout_s)ss "
          "reasoning_effort=%(reasoning_effort)s base_url=%(base_url)s" % settings)

    done = set() if args.demo else completed_pairs(output, settings["model"])
    todo = [(case, method) for case in cases for method in args.methods if (case["id"], method) not in done]
    n_calls = sum(MAJORITY_VOTES if method == "majority" else 1 for _, method in todo)
    print("Cases: %d | pending case/method pairs: %d | model calls: %d | output: %s"
          % (len(cases), len(todo), n_calls, output))
    if not todo:
        print("Nothing to do; all selected pairs already have results.")
        return

    from openai import OpenAI
    # api_key is a placeholder: Ollama ignores it. It is passed explicitly so that an
    # OPENAI_API_KEY in the environment is never sent anywhere.
    client = OpenAI(base_url=settings["base_url"], api_key="ollama",
                    timeout=settings["timeout_s"], max_retries=0)
    run_start = time.perf_counter()
    with open(output, "a") as handle:
        for i, (case, method) in enumerate(todo, 1):
            try:
                record = evaluate_case(client, settings, case, method)
            except Exception as exc:
                record = {"case_id": case["id"], "method": method, "model": settings["model"],
                          "error": "%s: %s" % (type(exc).__name__, exc),
                          "timestamp": datetime.now(timezone.utc).isoformat()}
            record["model_digest"] = model_info.get("digest")
            record["settings"] = settings
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            if args.demo:
                print_demo_record(record)
            else:
                print("[%d/%d] %s %-8s -> %s (%.1fs)" % (
                    i, len(todo), case["id"], method,
                    record.get("prediction", "ERROR: " + record.get("error", "")), record.get("latency_s") or 0))
    print("Finished %d case/method pairs in %.1f s. Saved to %s"
          % (len(todo), time.perf_counter() - run_start, output))
    if not args.demo:
        print("Next: python analyze.py --model %s" % settings["model"])


if __name__ == "__main__":
    main()

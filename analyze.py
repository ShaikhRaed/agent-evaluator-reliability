"""Compute metrics from results/predictions.jsonl and write tables and plots.

Metric definitions (n = number of cases a method was evaluated on):

  accuracy             correct predictions / n. ABSTAIN, INVALID and API errors count as incorrect.
  macro F1             unweighted mean of per-label F1 over the four labels. A prediction of
                       ABSTAIN/INVALID is a miss for the true label and a prediction of no label.
  per-category acc.    for each true label, the fraction of its cases predicted correctly (recall).
  confusion matrix     rows = true label, columns = predicted label (plus ABSTAIN and INVALID).
  false repair rate    among cases whose task and rubric are valid (AGENT_ERROR, NO_ERROR), the
                       fraction predicted TASK_ERROR or RUBRIC_ERROR, i.e. a valid task or rubric
                       would have been modified unnecessarily.
  missed repair rate   among cases with a defective task or rubric (TASK_ERROR, RUBRIC_ERROR), the
                       fraction predicted AGENT_ERROR or NO_ERROR, i.e. the defect would go unfixed.
                       Abstentions are counted in neither repair rate.
  abstention rate      fraction of cases predicted ABSTAIN (only the majority method can abstain).
  tokens               total and mean-per-case prompt + completion tokens, summed over all calls.
  latency              mean wall-clock seconds per case, summed over all calls (calls are sequential).
"""

import argparse
import json
import os

from evaluate import ABSTAIN, INVALID, LABELS, METHODS, results_dir

VALID_TASK_AND_RUBRIC = {"AGENT_ERROR", "NO_ERROR"}
NEEDS_REPAIR = {"TASK_ERROR", "RUBRIC_ERROR"}
PREDICTION_COLUMNS = LABELS + [ABSTAIN, INVALID]


def load_predictions(path):
    """Latest record per (model, case, method). Records with an error become INVALID predictions."""
    latest = {}
    with open(path) as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                latest[(record.get("model"), record["case_id"], record["method"])] = record
    records = list(latest.values())
    for record in records:
        if record.get("error"):
            record["prediction"] = INVALID
    return records


def compute_metrics(true_labels, predictions, tokens=None, latencies=None):
    n = len(true_labels)
    pairs = list(zip(true_labels, predictions))
    correct = sum(1 for t, p in pairs if t == p)

    f1_scores = []
    for label in LABELS:
        tp = sum(1 for t, p in pairs if t == label and p == label)
        fp = sum(1 for t, p in pairs if t != label and p == label)
        fn = sum(1 for t, p in pairs if t == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1_scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)

    per_category = {}
    for label in LABELS:
        subset = [p for t, p in pairs if t == label]
        per_category[label] = sum(1 for p in subset if p == label) / len(subset) if subset else None

    confusion = {t: {p: 0 for p in PREDICTION_COLUMNS} for t in LABELS}
    for t, p in pairs:
        confusion[t][p if p in PREDICTION_COLUMNS else INVALID] += 1

    valid = [p for t, p in pairs if t in VALID_TASK_AND_RUBRIC]
    defective = [p for t, p in pairs if t in NEEDS_REPAIR]

    metrics = {
        "n_cases": n,
        "accuracy": correct / n if n else None,
        "macro_f1": sum(f1_scores) / len(f1_scores),
        "per_category_accuracy": per_category,
        "false_repair_rate": sum(1 for p in valid if p in NEEDS_REPAIR) / len(valid) if valid else None,
        "missed_repair_rate": sum(1 for p in defective if p in VALID_TASK_AND_RUBRIC) / len(defective) if defective else None,
        "abstention_rate": predictions.count(ABSTAIN) / n if n else None,
        "invalid_rate": predictions.count(INVALID) / n if n else None,
        "confusion_matrix": confusion,
    }
    if tokens is not None:
        known = [t for t in tokens if t is not None]
        metrics["total_tokens"] = sum(known)
        metrics["mean_tokens_per_case"] = sum(known) / len(known) if known else None
    if latencies is not None:
        known = [t for t in latencies if t is not None]
        metrics["mean_latency_s"] = sum(known) / len(known) if known else None
    return metrics


def fmt(value, percent=True):
    if value is None:
        return "n/a"
    return "%.1f%%" % (100 * value) if percent else "%.0f" % value


def results_table(all_metrics):
    header = ("| Method | n | Accuracy | Macro F1 | False repair | Missed repair | Abstain "
              "| Mean tokens/case | Total tokens | Mean latency (s) |")
    lines = [header, "|" + "---|" * 10]
    for method, m in all_metrics.items():
        lines.append("| %s | %d | %s | %.3f | %s | %s | %s | %s | %s | %.2f |" % (
            method, m["n_cases"], fmt(m["accuracy"]), m["macro_f1"], fmt(m["false_repair_rate"]),
            fmt(m["missed_repair_rate"]), fmt(m["abstention_rate"]),
            fmt(m.get("mean_tokens_per_case"), False), fmt(m.get("total_tokens"), False),
            m.get("mean_latency_s") or 0.0))
    lines += ["", "Per-category accuracy:", "",
              "| Method | " + " | ".join(LABELS) + " |", "|" + "---|" * (len(LABELS) + 1)]
    for method, m in all_metrics.items():
        lines.append("| %s | %s |" % (method, " | ".join(fmt(m["per_category_accuracy"][l]) for l in LABELS)))
    return "\n".join(lines)


def make_plots(all_metrics, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = list(all_metrics)

    # Plot 1: per-category accuracy, grouped by true label.
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.8 / len(methods)
    for i, method in enumerate(methods):
        values = [all_metrics[method]["per_category_accuracy"][label] or 0 for label in LABELS]
        positions = [x + i * width - 0.4 + width / 2 for x in range(len(LABELS))]
        ax.bar(positions, values, width, label=method)
    ax.set_xticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy (recall)")
    ax.set_title("Per-category accuracy by method")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "accuracy_by_category.png"), dpi=150)
    plt.close(fig)

    # Plot 2: confusion matrices side by side.
    fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 4.2), squeeze=False)
    for ax, method in zip(axes[0], methods):
        matrix = all_metrics[method]["confusion_matrix"]
        grid = [[matrix[t][p] for p in PREDICTION_COLUMNS] for t in LABELS]
        ax.imshow(grid, cmap="Blues", vmin=0, vmax=10)  # 10 cases per true label
        for r, row in enumerate(grid):
            for c, value in enumerate(row):
                ax.text(c, r, str(value), ha="center", va="center", color="white" if value > 5 else "black")
        ax.set_xticks(range(len(PREDICTION_COLUMNS)))
        ax.set_xticklabels([p.replace("_ERROR", "") for p in PREDICTION_COLUMNS], rotation=45, ha="right")
        ax.set_yticks(range(len(LABELS)))
        ax.set_yticklabels([l.replace("_ERROR", "") for l in LABELS])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(method)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrices.png"), dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="model whose results to analyze (default: LLM_MODEL or qwen3:4b-instruct)")
    parser.add_argument("--predictions", help="default: results/<model>/predictions.jsonl")
    parser.add_argument("--dataset", default="data/cases.json")
    parser.add_argument("--out-dir", help="default: results/<model>/")
    args = parser.parse_args()

    from dotenv import load_dotenv
    load_dotenv()
    model = args.model or os.getenv("LLM_MODEL", "qwen3:4b-instruct")
    args.out_dir = args.out_dir or results_dir(model)
    args.predictions = args.predictions or os.path.join(results_dir(model), "predictions.jsonl")

    if not os.path.exists(args.predictions):
        print("No predictions found at %s. Results are pending; run evaluate.py first." % args.predictions)
        return

    with open(args.dataset) as handle:
        truth = {case["id"]: case["label"] for case in json.load(handle)}
    records = [r for r in load_predictions(args.predictions)
               if r["case_id"] in truth and r.get("model") == model]
    digests = sorted(set(str(r.get("model_digest")) for r in records))
    settings = records[-1].get("settings") if records else None

    all_metrics = {}
    for method in METHODS:
        rows = [r for r in records if r["method"] == method]
        if rows:
            all_metrics[method] = compute_metrics(
                [truth[r["case_id"]] for r in rows], [r["prediction"] for r in rows],
                [r.get("total_tokens") for r in rows], [r.get("latency_s") for r in rows])
    if not all_metrics:
        print("No matching predictions. Results are pending.")
        return

    table = results_table(all_metrics)
    note = ""
    if any(m["n_cases"] < len(truth) for m in all_metrics.values()):
        note = "\nNote: at least one method was run on a subset (n < %d). These are not full-dataset results.\n" % len(truth)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as handle:
        json.dump({"model": model, "model_digests": digests, "settings": settings,
                   "metrics": all_metrics}, handle, indent=2)
    with open(os.path.join(args.out_dir, "results_table.md"), "w") as handle:
        handle.write("Model: %s (digest %s)\n%s\n%s\n" % (model, ", ".join(digests), note, table))
    make_plots(all_metrics, args.out_dir)
    print("Model: " + model + note)
    print(table)
    print("\nWrote metrics.json, results_table.md, accuracy_by_category.png, confusion_matrices.png to " + args.out_dir)


if __name__ == "__main__":
    main()

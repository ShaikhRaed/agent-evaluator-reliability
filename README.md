# Agent Evaluator Reliability

Raed Shaikh ([shaikhraed](https://github.com/shaikhraed)), Mathematics and Computer Science, UC San Diego

This is a quick exploratory experiment on synthetic data, not a finished research result. A professor recommended [*WorkGenesis: Building the Worlds That Teach Agents to Work*](https://arxiv.org/abs/2609.39325) (arXiv:2609.39325) to me, and I wanted to try a small version of one of its ideas: execution-guided consistency verification. In this project, that means checking tasks, rubrics, and outputs against values computed by running code on the data. This project is not a reproduction of the paper and does not use its data, code, or setup.

## Motivation

When an LLM agent fails a graded task, the agent is not always the one at fault. The task might be impossible or inconsistent with its data, or the rubric might expect the wrong answer. If an LLM evaluator blames the wrong component, the fix goes to the wrong place: a valid task or rubric gets rewritten, or a broken one is left alone.

Research question: can independently computed evidence help an LLM evaluator tell agent errors, task defects, and rubric defects apart?

Hypothesis: giving the evaluator facts computed deterministically from the source data reduces wrong attributions and unnecessary changes to valid tasks and rubrics.

## Approach

For each case, the evaluator sees the source data, the task, the rubric, and the agent's deliverable, and chooses one label:

- `AGENT_ERROR`: the task and rubric are valid, and the deliverable is wrong.
- `RUBRIC_ERROR`: the task is valid, and the rubric states a wrong expected result or contradicts the task.
- `TASK_ERROR`: the task is contradictory, unsatisfiable, or inconsistent with its source data.
- `NO_ERROR`: everything is consistent, and the deliverable satisfies the rubric.

If a case has more than one problem, the root cause is labeled using the priority TASK > RUBRIC > AGENT. The evaluator is told this rule.

Three methods are compared. All use the same local model, base instructions, and sampling settings:

1. **single**: one LLM judgment.
2. **majority**: three independent judgments with the same input as single. A label needs at least 2 of 3 votes; otherwise the method abstains.
3. **verifier**: one judgment with an extra "Computed evidence" section produced by `verifier.py`.

The verifier is a small Python script that computes facts from the source data only. It never sees the rubric, the deliverable, or the label, and it never gives a verdict. It adds two things to the prompt:

- An automatic profile of every column, produced the same way for every case: min and max for numbers, date ranges, the distinct values of short text columns, and counts of missing values.
- The results of a few case-specific checks that Claude wrote from each task's text, such as sums, filters, schedule overlaps, free time slots, FIFO cost, and time zone conversion.

For example, in AP-03 the verifier computes a $1,060.00 subtotal, a $21.20 discount, and a $1,073.80 amount due. The model can then see that the deliverable matches these numbers and that the rubric's $1,073.10 does not. Run `python verifier.py --case AP-03` to see the full evidence.

## Dataset

`data/cases.json` contains 40 synthetic cases: 10 per label, with 2 of each label in each of five domains (invoice reconciliation, inventory, budgets, scheduling, and data reporting). Each case has `source_data`, `task`, `rubric`, `deliverable`, `checks`, `label`, and `explanation`. Only the first four are shown to the evaluator.

The defects include unsatisfiable constraints, references to data that does not exist, percentages that add up to 105%, a weekday that does not match the date, LIFO figures for a FIFO task, a mean reported as a median, a wrong denominator, the wrong date cutoff, and agent mistakes such as ignoring quantities on order or using the wrong case size. In a few task-error cases (AP-05, SCH-08, RPT-08), the deliverable quietly follows the flawed task, so the defect only shows up when the task is checked against the data.

`data/dev_cases.json` contains 4 separate development cases, one per label. They were used for the demo and a pilot run and are not part of the results.

## Running the Experiment

Everything runs locally with [Ollama](https://ollama.com) and needs no API key. `evaluate.py` only accepts endpoints on `localhost`.

Setup (macOS with Homebrew, Python 3.9):

```
brew install ollama
brew services start ollama
ollama pull qwen3:4b-instruct

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

Demo and reproduction:

```
python evaluate.py --dry-run --demo      # offline: print the prompts for dev case DEV-02
python evaluate.py --demo                # live: all three methods on DEV-02

python evaluate.py --dataset data/dev_cases.json      # optional pilot on the 4 dev cases
python analyze.py                        # recompute tables and plots from the committed predictions
```

`python evaluate.py` with no arguments resumes `results/qwen3_4b-instruct/predictions.jsonl`. Because that file already contains all 120 results, it makes no model calls. To reproduce the experiment from scratch without touching the original predictions, write to a separate file:

```
python evaluate.py --output results/rerun/predictions.jsonl          # 200 model calls
python analyze.py --predictions results/rerun/predictions.jsonl --out-dir results/rerun
```

`evaluate.py` still appends one line of run metadata to `results/qwen3_4b-instruct/run_info.jsonl`. Run `git checkout results/qwen3_4b-instruct/run_info.jsonl` to undo it.

Settings come from environment variables or a `.env` file (see `.env.example`). The defaults were used for the results below: `qwen3:4b-instruct`, temperature 0.7, a 400-token output limit, and thinking turned off. Each call uses a fixed seed derived from the case, the method, and the call number. Results for each model are written to `results/<model>/`. An interrupted run resumes where it stopped. Keep the computer awake during a full run.

Metrics are defined in `analyze.py`. Two of them are specific to this experiment. The *false repair rate* is the share of cases with a valid task and rubric that were labeled TASK_ERROR or RUBRIC_ERROR. The *missed repair rate* is the share of task or rubric defects that were labeled AGENT_ERROR or NO_ERROR. Abstentions, invalid predictions, and execution errors all count as incorrect. An *invalid prediction* means the model replied, but no label could be parsed from the reply. An *execution error* means a call still failed after 3 retries, for example because of a timeout or connection error.

## Results

One full run was made on 2026-12-11 with `qwen3:4b-instruct` (Q4_K_M quantization, digest `0edcdef34593`, Ollama 0.40.21) on an Apple M5 with 16 GB of memory. It produced 120 predictions from 200 model calls. There were no execution errors, and 2 of the 120 predictions were invalid (details below). All raw records are in `results/qwen3_4b-instruct/predictions.jsonl`.

| Method | Accuracy | Macro F1 | False repair | Missed repair | Total tokens | Tokens/case | Latency/case |
|---|---|---|---|---|---|---|---|
| single | 52.5% | 0.504 | 0% | 75% | 31,520 | 788 | 6.6 s |
| majority | 52.5% | 0.501 | 0% | 80% | 93,905 | 2,348 | 17.4 s |
| verifier | 62.5% | 0.628 | 0% | 60% | 42,806 | 1,070 | 6.8 s |

![Per-category accuracy](results/qwen3_4b-instruct/accuracy_by_category.png)

![Confusion matrices](results/qwen3_4b-instruct/confusion_matrices.png)

Paired comparison with the single method:
- **Verifier right, single wrong (6 cases):** BUD-03, BUD-06, BUD-07, SCH-08, RPT-03, RPT-07.
- **Single right, verifier wrong (2 cases):** STK-06, SCH-03.
- **Both right or both wrong (32 cases):** 19 both right, 13 both wrong.

An exact two-sided McNemar test on the 6 vs. 2 discordant cases gives p = 0.29, so the 10-point difference is not statistically significant at this sample size. The comparison with majority voting has the same split, because majority and single were correct on exactly the same cases.

What I take from this run:
- Most of the improvement came from rubric errors, where the rubric states a wrong number that the evidence contradicts. RUBRIC_ERROR went from 2/10 to 5/10. Task errors stayed hard for every method (2–3/10).
- The model leaned heavily toward `AGENT_ERROR`, choosing it for 28 of 40 cases with the single method and 23 with the verifier. That is why the false repair rate was 0% everywhere, so this run could not test the part of the hypothesis about unnecessary changes to valid tasks and rubrics. The visible effect was on missed repairs: 75% → 60%.
- Majority voting added nothing. The three votes agreed on 37 of 40 cases, at three times the tokens.
- The verifier cost 36% more tokens than a single call and used 54% fewer than majority voting.

Looking at the wrong predictions:
- **Label contradicts the explanation.** Several explanations agree that the deliverable is correct, or that the rubric is wrong, and still end in `AGENT_ERROR`. Examples: AP-07, SCH-06, AP-08, and SCH-03 with the verifier.
- **Root-cause rule not applied.** In AP-05 and RPT-04, the model notices that the task conflicts with the data but blames the agent anyway.
- **Invalid predictions (not execution errors).** Three calls hit the 400-token limit while the model went back and forth between labels. That produced two `INVALID` predictions (AP-03 single, STK-06 verifier) and one invalid vote in SCH-02 majority. These count as incorrect and were not re-run.

Record keeping: SHA-256 hashes of the dataset and code are in `results/qwen3_4b-instruct/frozen_sha256.txt`. They were recorded at 09:12:04 UTC, one second after the final run started (09:12:03) and before its first prediction was written (09:12:10). The hashed files were last modified at or before 09:07 UTC, and the hashes still matched after the run. The run took about 12 hours of wall-clock time because the laptop kept going to sleep. The model time summed to about 20 minutes.

## Limitations

- **Small synthetic dataset.** There are 40 generated cases, 10 per label, so each per-category number moves in steps of 10 points, and the main comparison rests on 8 discordant cases.
- **Same-author bias.** One process wrote the cases, the labels, and the verifier checks. Claude generated all three, as described in the acknowledgment. An audit before the run found that some case-specific checks were chosen with knowledge of where the defect was (for example, grouping by currency in AP-05 and computing a weekday in SCH-08), and that empty or failed check results only occurred in TASK_ERROR cases. The automatic column profile was added and one check that reproduced an agent's mistake was removed, but the other case-specific checks remain. A fairer setup would generate checks without access to the labels.
- **Evidence close to the answer.** When the task is valid, the checks compute the correct result. So this experiment measures whether the model uses evidence it is given, not whether useful evidence can be produced automatically.
- **No independent annotation.** No second annotator checked the labels. Three cases that looked ambiguous (STK-07, RPT-04, RPT-08) were reviewed before the run, and STK-07 was reworded. RPT-08 is still debatable.
- **One small model, one run.** All results come from a single 4B-parameter, 4-bit model, one set of instructions, and one seeded run. They may not hold for other models, prompts, or repeated runs.
- **Not real agent output.** The deliverables are short texts generated as part of the dataset, not outputs from actual agents.

## Authorship and AI assistance

My part: I set the research question and chose the experimental approach, which was to compare a single judgment, majority voting, and evidence from deterministic checks. I set the project's constraints, reviewed the preliminary findings, and asked for methodological changes before the final run, including the leakage audit, rewording an ambiguous case, and the automatic data profile. I ran the live demo and the final 40-case evaluation myself.

Claude's part: Claude (Anthropic), used through Claude Code, generated the synthetic cases with their labels and explanations. It also implemented the deterministic verification algorithm, wrote the evaluation and analysis pipeline and the tests, and prepared this documentation.

I did not write the verification algorithm myself, and I did not manually validate the entire dataset. I reviewed three cases in detail (STK-07, RPT-04, RPT-08).

## License

MIT. See `LICENSE`.

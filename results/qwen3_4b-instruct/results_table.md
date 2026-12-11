Model: qwen3:4b-instruct (digest 0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0)

| Method | n | Accuracy | Macro F1 | False repair | Missed repair | Abstain | Mean tokens/case | Total tokens | Mean latency (s) |
|---|---|---|---|---|---|---|---|---|---|
| single | 40 | 52.5% | 0.504 | 0.0% | 75.0% | 0.0% | 788 | 31520 | 6.59 |
| majority | 40 | 52.5% | 0.501 | 0.0% | 80.0% | 0.0% | 2348 | 93905 | 17.39 |
| verifier | 40 | 62.5% | 0.628 | 0.0% | 60.0% | 0.0% | 1070 | 42806 | 6.79 |

Per-category accuracy:

| Method | AGENT_ERROR | RUBRIC_ERROR | TASK_ERROR | NO_ERROR |
|---|---|---|---|---|
| single | 100.0% | 20.0% | 20.0% | 70.0% |
| majority | 100.0% | 20.0% | 20.0% | 70.0% |
| verifier | 100.0% | 50.0% | 30.0% | 70.0% |

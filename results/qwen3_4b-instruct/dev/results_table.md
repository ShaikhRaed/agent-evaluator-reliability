Model: qwen3:4b-instruct (digest 0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0)

| Method | n | Accuracy | Macro F1 | False repair | Missed repair | Abstain | Mean tokens/case | Total tokens | Mean latency (s) |
|---|---|---|---|---|---|---|---|---|---|
| single | 4 | 75.0% | 0.667 | 0.0% | 0.0% | 0.0% | 492 | 1967 | 3.41 |
| majority | 4 | 75.0% | 0.667 | 0.0% | 0.0% | 0.0% | 1466 | 5865 | 8.88 |
| verifier | 4 | 100.0% | 1.000 | 0.0% | 0.0% | 0.0% | 678 | 2714 | 3.74 |

Per-category accuracy:

| Method | AGENT_ERROR | RUBRIC_ERROR | TASK_ERROR | NO_ERROR |
|---|---|---|---|---|
| single | 100.0% | 100.0% | 0.0% | 100.0% |
| majority | 100.0% | 100.0% | 0.0% | 100.0% |
| verifier | 100.0% | 100.0% | 100.0% | 100.0% |

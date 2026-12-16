# Report-ready historical results (partial audit)

Resume Repair V6 was initialized from the frozen Generator v9 and fine-tuned on 500 training examples for three epochs (375 optimizer steps), with BF16 precision, Adafactor, learning rate 5e-5, per-device batch size 1 and gradient accumulation 4. The archived training report records 294.81 s of training wall time and 5.092 samples/s. The historical runbook identifies an RTX A6000; GPU count was not directly recovered, so the conditional single-GPU cost is 0.08189 GPU-hours. Peak memory and utilization are unavailable. The 1,000-example Repair budget includes the separately trained no-feedback baseline.

| Controlled method | ID success | OOD success | ID attempts | OOD attempts |
|---|---:|---:|---:|---:|
| No-feedback | 132/162 | 132/162 | 162 | 162 |
| Self-feedback | 139/162 | 146/162 | 156 | 161 |
| Executor-feedback | 148/162 | 152/162 | 160 | 162 |

| Generator-output method | Success | Repair attempts | Invocation rate |
|---|---:|---:|---:|
| Direct | 123/162 | 0 | 0% |
| Self-feedback | 147/162 | 52 | 32.10% |
| Executor-feedback | 153/162 | 39 | 24.07% |

Executor-feedback achieves higher success with 25% fewer repair attempts than Self-feedback in the archived generator-output evaluation. This is evidence of reduced repair invocation frequency, not measured token or latency savings. The controlled CPU replay took 531.40 s across all 972 condition-case evaluations, including model loading and cached feedback. The original live generation archive took 170.74 s across all archived branches excluding model loading. Neither aggregate identifies condition-specific runtime. Exact token totals and live component latency remain unavailable; prefix preservation avoids regenerating retained actions but does not establish reuse of neural computation.

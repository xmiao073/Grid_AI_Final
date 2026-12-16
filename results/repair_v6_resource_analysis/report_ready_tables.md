# GPU Resource Analysis

The December 1 run initialized FLAN-T5-base from Generator v9 and fine-tuned Resume Repair V6 on 500 examples for three epochs. The training script used 49 validation examples. The protocol budgets of 1,000 training and 50 validation examples do not describe the rows processed by this run. The runbook identifies an RTX A6000 server. Saved Trainer arguments confirm one GPU and one process. Training took 294.81 s (0.08189 GPU-hours), including the overhead of the training call. Trainer internally reported 294.56 s, 5.092 examples/s and 1.273 updates/s. These durations overlap.

| Historical training parameter | Value |
|---|---:|
| Per-device batch / accumulation / effective batch | 1 / 4 / 4 |
| Updates / epochs / seed | 375 / 3 / 42 |
| Optimizer / learning rate | Adafactor / 0.00005 |
| Precision / gradient checkpointing | BF16 / enabled |

The measurement excludes queue time, CPU preparation, separate evaluation and other development runs. Peak GPU memory, average utilization, allocation duration and total development cost were unavailable.

# Token Cost and Computational Cost Analysis

## Training

| Stream | Raw text | With EOS per epoch | Mean | Median | P95 | Three epochs |
|---|---:|---:|---:|---:|---:|---:|
| Source | 131,029 | 131,529 | 263.06 | 264 | 270 | 394,587 |
| Target | 11,129 | 11,629 | 23.26 | 23 | 36.05 | 34,887 |

Retokenizing the archived training fields with the checkpoint tokenizer yielded 429,474 non-padding tokens over three epochs. The collator added no padding at microbatch size one. No sequence was truncated.

## A. Controlled same-checkpoint ablation

The historical CPU replay took 531.40 s including model loading and cached diagnoses across all six groups. The supplementary FP32 CPU replay reproduced the exact historical record digest. Each row includes all 162 cases. Skipped calls contribute zero tokens.

| Split | Condition | Success | Repair calls | Input | Estimated output | Reduction vs. control (paired 95% CI) |
|---|---|---:|---:|---:|---:|---:|
| ID | No feedback | 132 | 162 | 42,523 | 3,874 | Reference |
| ID | Self | 139 | 156 | 40,912 | 2,626 | 32.2% (27.4–36.7) |
| ID | Executor | 148 | 160 | 41,978 | 2,568 | 33.7% (29.3–37.9) |
| OOD | No feedback | 132 | 162 | 42,523 | 3,874 | Reference |
| OOD | Self | 146 | 161 | 42,251 | 2,855 | 26.3% (21.5–30.8) |
| OOD | Executor | 152 | 162 | 42,514 | 2,799 | 27.7% (23.0–32.1) |

The same V6 model replanned from step zero in the control. Executor retained 3.01 actions per ID attempt and 4.36 per OOD attempt. Parsed suffixes averaged 2.36 and 2.71 actions, respectively, compared with 4.35 for full replanning. Both feedback methods produced longer outputs on OOD than ID. Retention avoids rewriting earlier actions, but the model still encodes a full grid prompt. The reduction concerns retokenized selected text, with paired bootstrap intervals over cases. Beam width four adds search work that selected text length cannot capture.

Self used cached diagnoses. Reconstructing live verification adds 50,890 ID and 52,958 OOD encoder tokens, exceeding the respective savings of 1,248 and 1,019 selected output tokens by count. Encoder and decoder tokens have different computational costs. These counts alone cannot determine whether verification offsets the latency savings.

## B. Generator-produced cases

| Method | Success | Routed to repair | Repair calls | Neural calls | Input tokens | Estimated output tokens |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 123/162 (75.93%) | 0 | 0 | 162 | 42,523 | 3,779 |
| Self | 147/162 (90.74%) | 52 (32.10%) | 50 | 511 | 110,214 | 5,116 |
| Executor | 153/162 (94.44%) | 39 (24.07%) | 39 | 201 | 52,848 | 4,844 |

Each method includes the same 162 Generator requests. Self routed 52 cases to repair, two of which reached the goal with the retained prefix alone. TextVerifier V9 processed 31,418 movement tokens and 23,041 coordinate tokens across 162 movement calls and 137 batches of cache misses. Its scores contribute no generated text. Self added 13,232 repair input tokens and approximately 1,337 output tokens. Executor added 10,325 and 1,065, respectively. All output counts are retokenized estimates from archived selected text, excluding special tokens.

Relative to Direct, Self gained 14.81 percentage points and Executor gained 18.52. Executor achieved six more successes than Self while using 310 fewer neural calls. Executing the 162 candidate plans on CPU took 0.524 ± 0.021 ms per complete pass (30 supplementary repetitions, mean ± sample SD), excluding model inference and scoring of repaired plans. The historical CUDA pipeline took 170.74 s including an additional V4 branch and excluding model loading. This shared timer cannot establish method-specific latency, memory use or runtime per success. Executor offered the strongest observed trade-off in success and neural workload. A latency advantage remains unverified.

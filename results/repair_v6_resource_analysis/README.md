# Repair V6 resource analysis — partial evidence recovery

## Executive Summary
Historical training report recovered: 294.809507 s, 500 training examples, 49 model validation examples, 3 epochs, 375 optimizer steps. The 1,000-example budget includes the independent baseline. No new GPU measurement was performed: remote SSH access was unavailable in the analysis environment.

## GPU Resource Analysis
See training_resources.json. A6000 is documented by the historical runbook. GPU count is inferred, not directly confirmed; single-GPU conditional cost is 0.08189153 GPU-hours. Job allocation, utilization and peak memory remain unavailable.

## Training Token Cost
See training_token_cost.json. Archived maxima are 273 input and 52 target tokens. These are not total token counts. The training code rejects over-limit examples rather than truncating. Exact totals require local tokenization.

## Inference Token Cost
See inference_token_cost.csv. All six controlled groups are represented; attempts are recorded, not physical batched generate calls. Token metrics are unavailable. Self diagnoses were cached in the controlled experiment.

## Computational Cost
See computational_cost.csv. CPU controlled replay and historical live pipeline timings are different scopes; no per-condition latency is available. Live archive timings include the historical V4 comparison, not just the three selected branches.

## Performance–Cost Trade-off
Executor feedback improves success and reduces repair attempts relative to Self feedback on Generator output (39 vs 52), but actual token and latency savings are not established. Five Self regressions vs zero Executor regressions were observed.

## Limitations
No CUDA access, no direct weight-byte rehash, no scheduler logs, no protected records copied, no new inference. No claim of lower measured computational cost.

## Reproduction Instructions
See measurement_protocol.md and provenance.md. Do not retrain. Use authorized local archives and materialized checkpoint only. This is a partial audit, not a completed benchmark.

# Resume Repair V6 resource analysis

## Executive Summary

The final run used 0.08189 GPU-hours. On 162 Generator cases Executor achieved 153 successes with 39 neural repair calls. Self achieved 147 with 50 repair calls plus 299 verifier calls. These comparisons describe model workload. Whole-method latency and GPU memory remain unavailable.

## GPU Resource Analysis

[Historical resources](training_resources.json) combine a server runbook, CUDA training report, Trainer log and saved arguments. One GPU × 294.8095 seconds gives the final training cost. The course ceiling, smoke test and other runs are excluded.

## Training Token Cost

[Recomputed training counts](training_token_cost.json) cover 500 rows over three epochs, or 394,587 source and 34,887 label tokens including EOS. The independent model is excluded.

## Inference Token Cost

[Controlled replay](inference_token_cost.csv) uses one checkpoint across 162 paired cases per split. The replay reproduced the archived record digest exactly. Selected output text was 26.3–33.7% shorter with feedback by retokenized length. [Report tables](report_ready_tables.md) discuss paired effects.

## Computational Cost

[Historical timings](computational_cost.csv) cover shared experiments. [Pipeline counts](pipeline.csv) reconstruct neural calls and tokens from the Generator archive. [Component data](components.csv) separate reconstructed verifier inputs from newly measured CPU execution times. ID and OOD verifier counts describe a live alternative to cached feedback and are excluded from the cached replay.

## Performance–Cost Trade-off

Relative to Direct, Self gained 24 net successes for 349 extra neural calls and Executor gained 30 for 39 extra calls. That amounts to 14.54 and 1.30 additional calls per net gain. Calls differ in batch size, architecture and decoding work. These ratios cannot establish seconds per success.

## Limitations

This is a post-hoc exposed-test comparison. The original controlled record file was unavailable. Historical mixed timings cannot support a latency reduction or a ranking by GPU-hours. New measurements used CPU only. Blank cells and JSON null indicate unavailable values unless a field is inapplicable.

## Reproduction Instructions

See [measurement protocol](measurement_protocol.md), [evidence inventory](provenance.md) and [aggregation code](../../scripts/resource_analysis/). Only aggregate data may be published from the private replay.

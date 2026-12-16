# Provenance
Audit baseline final repository commit da814ea7d571e7dcc14723be4a318ba002664c2c; historical repository tree/commit ref fa4b19327100a79a69beef11cd5341709bade093.
- [Historical training report](https://github.com/qingyangli310/AIAA4051_project/blob/fa4b19327100a79a69beef11cd5341709bade093/results/repair_v6_resume/run_report.json), blob 98788dfb1e1c4a6e610a041aac76c8ee1849039f.
- [Historical runbook](https://github.com/qingyangli310/AIAA4051_project/blob/fa4b19327100a79a69beef11cd5341709bade093/docs/REPAIR_V6_RUNBOOK.md).
- [Historical live timing summary](https://github.com/qingyangli310/AIAA4051_project/blob/fa4b19327100a79a69beef11cd5341709bade093/results/REPAIR_V6_FULL_TEST.md).
- Final repo: results/fair_v6_feedback_ablation/report.json, results/pipeline_v6_live_generation/report.json, results/repair_v6_resume/executor_smoke_20261206.json, configs/pipeline_v6_posthoc_locked.json, data/repair_v6_resume/manifest.json, scripts/train_part1.py, scripts/run_fair_v6_feedback_ablation.py.
- Checkpoint LFS oid and historical report references match aaa1a63abf0da7fa18c972113f002f42b11d7538c77d179cef308e6d416ebbea (verified below).
- GPU-hours = train_seconds / 3600 with one confirmed GPU. Counts and rates copied or arithmetically derived from archived aggregates. No protected records, prompts, credentials or private paths included.

## Server audit

The final model bytes were independently hashed on the CUDA host. The digest matches both the LFS object and controlled report. Baseline audit commit 94959009952d9ce923b8161a56d929c2a64427b3. Archive-relative SHA-256 inventory below.

| File | SHA-256 |
|---|---|
| results/repair_v6_resume/run_report.json | 14d462c1017d8ac21312f5c0f8244ca90f7604f17ebef754adcedf17ca6f2316 |
| results/repair_v6_resume/train_log.json | 81f4db7217da8cb2b5c35db6133413a4d17baf28f2a282586d16fe3d7a921896 |
| results/repair_v6_resume/checkpoint-final/training_args.bin | 4e239a7ec05e852f3e8bd5a7c0f74087f28599e9daee6a525e28de7098da5e2f |
| checkpoint-final/tokenizer.json (Repair, Generator and movement tokenizer identical) | 4d4b21a8cc7c0407dafd8ac6215269cd05c8e49a521c3580479b567879526160 |
| Generator v9 model.safetensors, also the initialization for Repair | bbf45876009d69b0907a36066ae55404496f34455175f18c3ae934df49aafaf9 |
| src/models/text_verifier_v9.py | 0a017714f300ebaf5b6232bc774e42e5dea300ab6f06a0fb2574f4f8312ecfdb |
| results/pipeline_v6_live_generation/records.jsonl | 40692d4e0fc56c506cfb98af54015b8a6aa96e4f2aa413442fe17e78eac14837 |
| results/pipeline_v6_live_id/records.jsonl | c3bc7ce0cb8750227676fcb527e9a8ab8246998ea0a4b6c4748f35e1d47083c0 |
| results/pipeline_v6_live_ood/records.jsonl | 77a6f241972942a8b9b55d486f19de25b5afaee6afa6ef404bc11970e3cadb17 |

Historical measured records include results/pipeline_v6_{generation,id,ood}_run.log (elapsed_seconds), train_log.json (step 375 at epoch 3), run_report.json and the two scalar device fields in training_args.bin. scripts/train_part1.py measures trainer.train() with perf_counter. GPU-hours use this outer duration times one GPU divided by 3,600. The runbook names the A6000 server. No per-device training telemetry, scheduler accounting or exact job timestamps were recovered. File timestamps cannot establish job boundaries. No cost is assigned to other attempts or CPU data preparation.

The archived generation protocol points to V6 for Self and Executor. Its legacy no-feedback branch uses V4 and is excluded from all method counts. The shared live timer includes that branch. Historical fair results use the separate CPU report. Input digests match its archives field. Configuration parameters include seed 42, beam width 4, 128-token cap and deterministic decoding.

The supplementary CPU replay produced records.jsonl SHA-256 8f2d60faf04c1d0743f7c4dbfe5e28839e0665d8cb2c1f54265ad3ef550a41f7, exactly matching generated_records_sha256 in the original fair report. All six success and attempt counts match. The 1,627.86 s replay timer covers model loading, batched inference and postprocessing. It is a newly measured result. The 531.40 s historical CPU timer refers to a different run. Neither isolates methods.

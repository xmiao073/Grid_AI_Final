# Runtime model assets

The approved runtime checkpoints are included as Git LFS objects, with their
configuration and tokenizer files. They match the identities pinned in
`configs/pipeline_v6_posthoc_locked.json`. No retraining or model conversion
was performed. Model weight bytes total 2,914,422,577 (about 2.91 GB).

Install Git LFS before cloning, or run the following in an existing checkout
of the branch containing these assets:

```bash
git lfs install
git lfs pull
git lfs fsck
```

The included directories are:

- `artifacts/generation_trace_v9/checkpoint-final`
- `artifacts/verifier_v7/checkpoint-best` (encoder and step head)
- `artifacts/repair_v6_resume/checkpoint-final`
- `external/flan-t5-base`

The first three checkpoints were copied from the local checkout of
`qingyangli310/AIAA4051_project` at
`eb9a3e9fdba5cd4717fd293b9a7386bd183c3fef`. The original Flan-T5-base snapshot
uses revision `7bcac572ce56db69c1ea7c8af255c5d7c9672fc2`; its existing
manifest and Apache 2.0 license remain under `external/flan-t5-base`.
Weight sizes and SHA-256 digests are recorded in
[`configs/runtime_model_assets.json`](../configs/runtime_model_assets.json).
The locked evaluation runner also checks checkpoint hashes before inference.

A Git LFS pointer is a small text reference, not a loadable model. A successful
checkout must contain the actual files at the sizes listed in the manifest.

The independent no-feedback Repair V6 checkpoint (`fb2467ad...`), historical
V4 no-feedback checkpoint, and frozen evaluation inputs are not included.
Obtain them from the team storage locations in
[the pipeline runbook](PIPELINE_RUNBOOK.md). Use `--executor-only` for the
selected Executor-feedback system without the historical V4 baseline.

This asset migration verifies file identities, not a new inference result.
Follow the runbook to install the Python/CUDA dependencies and run the smoke
evaluation once the required input data is available.

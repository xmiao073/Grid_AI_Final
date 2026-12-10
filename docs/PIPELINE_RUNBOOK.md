# Final pipeline runbook

The final system uses Generator v9, TextVerifierV9 (Member B), and Resume
Trace Repair v6. TextVerifierV9 combines the Verifier v7 movement encoder and
step head with a coordinate scorer from the original Flan-T5-base snapshot.
The Executor-feedback condition uses the symbolic Executor diagnosis to
retain the valid prefix and generate a suffix. The controlled feedback
ablation runs No-feedback, Self-feedback, and Executor-feedback through one
shared Repair v6 checkpoint. The independent Repair v6 baseline remains a
separate, historically useful system comparison.

## Environment and assets

Install a CUDA-enabled PyTorch build for the host first. The migration was
validated with an RTX A6000, PyTorch 2.6.0+cu124 and Transformers 4.57.6.
Install the remaining Python packages with
`python -m pip install -r requirements-project6.txt`.

Generator v9, Verifier v7 (including the step head), Resume Trace Repair v6,
and the original Flan-T5-base snapshot are included through Git LFS. See
[MODEL_ASSETS.md](MODEL_ASSETS.md) for download and checksum instructions.
The independent no-feedback V6 checkpoint and frozen evaluation inputs remain
external. The historical V4 no-feedback checkpoint is also not included.

For the remaining external assets, ask the team for access to the project GPU storage. Paths below are relative
to the authorized account's project storage root. Supply full checkpoint
directories with model, config and tokenizer files. The lock verifies the
model and data bytes before running. The Flan snapshot's full file manifest
and Apache 2.0 license are under [external/flan-t5-base](../external/flan-t5-base/).

| Asset | Location under authorized storage root |
| --- | --- |
| Generator v9 | `project6_verify_20261123/artifacts/generation_trace_v9/checkpoint-final` |
| Verifier v7 encoder and step head | `project6_repair_v6_20261201/artifacts/verifier_v7/checkpoint-best` |
| Flan-T5-base snapshot | `hf_cache_project6/hub/models--google--flan-t5-base/snapshots/7bcac572ce56db69c1ea7c8af255c5d7c9672fc2` |
| Repair v6 Executor-feedback | `project6_repair_v6_20261201/results/repair_v6_resume/checkpoint-final` |
| Independent Repair v6 no-feedback | `AIAA4051/v6_matched_20261205.JXSzTV/repo/results/repair_v6_independent_no_feedback/training/checkpoint-final` |
| Generator Dev100 | `project6_repair_v6_20261201/artifacts/generation_trace_v9/data/transformed_dev.jsonl` |
| Repair frozen ID/OOD | `project6_repair_v6_20261201/data/part1/repair_id_test.jsonl` and `repair_ood_test.jsonl` |
| Generation held-out | `project6_repair_v6_20261201/data/part1/generation_id_test.jsonl` |
| Archived Dev100 Generator candidates for the independent baseline | `project6_repair_v6_20261201/results/generator_v9_verifier_text_v9_dev100/records.jsonl` |
| Job 909760 training package | `verifier_v5_teammate_20261127/verifier_v5_teammate_handoff`, final input under `outputs/obstacle_pairs_v5_direct_20261127_143426/data` |
| Derived 150-pair ID mapping | `AIAA4051/grid-final-acceptance.5jl819/verifier-pairs-rebuilt/pair-id-map.jsonl` |

Generator Dev100 and the approved Repair training inputs are now versioned in
this repository. The frozen Repair ID/OOD and Generation held-out JSONL files
remain outside the public repository. Their exact row counts, SHA-256 values,
and authorized CUDA locations are recorded in
[the data migration inventory](DATA_MIGRATION_INVENTORY.md).

Use a private, writable destination for full run outputs. The frozen inputs
listed here are the source project's previously exposed test sets. Follow the
target README's separate Blind Test v1 procedure.

## Executor-feedback smoke

Set `ASSETS` and `RUNS` for your authorized environment.

```bash
ARCHIVE="$ASSETS/project6_repair_v6_20261201"
python scripts/run_v6_locked_evaluation.py --stage smoke --executor-only \
  --data "$ARCHIVE/artifacts/generation_trace_v9/data/transformed_dev.jsonl" \
  --generator-checkpoint "$ASSETS/project6_verify_20261123/artifacts/generation_trace_v9/checkpoint-final" \
  --verifier-checkpoint "$ARCHIVE/artifacts/verifier_v7/checkpoint-best" \
  --verifier-base-checkpoint "$ASSETS/hf_cache_project6/hub/models--google--flan-t5-base/snapshots/7bcac572ce56db69c1ea7c8af255c5d7c9672fc2" \
  --repair-checkpoint "$ARCHIVE/results/repair_v6_resume/checkpoint-final" \
  --output-root "$RUNS"
```

`smoke` runs the first three rows of the hash-verified Dev100. For
`--stage dev`, keep that input. For `id`, `ood` or `generation`, pass the
corresponding file in the table. By default, this runner excludes the separately
trained historical V4 no-feedback baseline. Use `--executor-only` for the
selected Executor-feedback system. To reproduce the archived V4 comparison,
explicitly add `--include-historical-v4-no-feedback`; this historical baseline
is not the controlled same-checkpoint V6 feedback ablation described below.

## Controlled same-checkpoint feedback ablation

Use this experiment for a controlled inference-time comparison. All three
conditions share one Repair V6 checkpoint and decoding configuration:

- No-feedback resumes at step 0, sees no diagnosis, and preserves no prefix.
- Self-feedback uses the archived TextVerifierV9 diagnosis.
- Executor-feedback recomputes the symbolic Executor diagnosis.

The input files are the authorized archived `records.jsonl` outputs because
they contain the paired candidate plus the archived Self-feedback diagnosis.
They are protected evaluation artifacts and must not be committed.

```bash
REPAIR="$ARCHIVE/results/repair_v6_resume/checkpoint-final"
python scripts/run_fair_v6_feedback_ablation.py \
  --id-archive "$ARCHIVE/results/pipeline_v6_live_id/records.jsonl" \
  --ood-archive "$ARCHIVE/results/pipeline_v6_live_ood/records.jsonl" \
  --checkpoint "$REPAIR" \
  --output "$RUNS/fair-v6-feedback-ablation" \
  --device cuda:0 \
  --batch-size 24 \
  --beams 4
```

The runner writes `records.jsonl` and `report.json` to the private output
directory. Publish only the aggregate report after replacing local paths and
confirming that no protected rows are included. The checked-in aggregate and
interpretation are under
[`results/fair_v6_feedback_ablation`](../results/fair_v6_feedback_ablation/README.md).
The published CPU run produced ID 132/139/148 and OOD 132/146/152 for
No-feedback/Self-feedback/Executor-feedback, respectively.

## Independent no-feedback comparison

```bash
NF="$ASSETS/AIAA4051/v6_matched_20261205.JXSzTV/repo/results/repair_v6_independent_no_feedback/training/checkpoint-final"
python scripts/run_v6_independent_no_feedback.py evaluate --split dev100 \
  --checkpoint "$NF" \
  --data "$ARCHIVE/results/generator_v9_verifier_text_v9_dev100/records.jsonl" \
  --output "$RUNS/no-feedback-dev100"
for split in id ood; do
  python scripts/run_v6_independent_no_feedback.py evaluate --split "$split" \
    --checkpoint "$NF" --data "$ARCHIVE/data/part1/repair_${split}_test.jsonl" \
    --output "$RUNS/no-feedback-$split"
done
```

This is a system-level comparison with a separately trained checkpoint, not
the controlled same-checkpoint feedback ablation above. The independent
evaluator verifies the archived checkpoint SHA-256 by default.
It records the input, checkpoint and evaluator hashes. Beam width is four,
with a maximum of 128 new tokens. For a separately retrained checkpoint,
provide its actual expected digest using `--checkpoint-sha256`.

## Optional retraining inputs

Generator Dev100 is archived at
`artifacts/generation_trace_v9/data/transformed_dev.jsonl`. Repair's paired
training views are under `data/repair_feedback_localized_v4/`, and the exact
Resume Trace v6 checkpoint inputs are under `data/repair_v6_resume/`.
The Generator training entry point is documented in
[its source package](../generation_trace_v9/README.md).

To prepare the independent V6 training data, use
`scripts/run_v6_independent_no_feedback.py prepare --source "$ARCHIVE/data/repair_feedback_localized_v4/no_feedback" --output "$RUNS/no-feedback-data"`.
The runner checks the hashes of the 500 Train and 50 Dev rows it produces.
Use its `train` command with the locked Generator and the prepared files.
The [B handoff](member_b_v9_handoff/README.md) documents the verified 909760
inputs and how to rebuild its training set in the authoring environment. The
Repair V6 training-data source files are not yet included in this repository;
obtain the exact frozen Train/Dev files and their manifest from the original
Repair owner before attempting to rebuild or retrain. See the
[migration completion checklist](MIGRATION_COMPLETION_CHECKLIST.md).

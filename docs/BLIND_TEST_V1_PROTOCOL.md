# Blind Test v1 — preparation protocol

## Scope

Prepare a new paired evaluation cohort with 162 ID single-error rows and 162
OOD double-error rows, each pair sharing one newly generated 6×6 environment,
start, goal, and shortest reference path. This is a new synthetic evaluation
cohort, not an official PPNL test split.

## Non-negotiable leakage controls

1. Scan a full local checkout of the legacy repository, including every JSON
   and JSONL artifact, for historical `environment_id` values and 6×6 layout
   hashes. Do not rely only on Train/Dev/Held-out manifests.
2. Environment identity follows the legacy definition: 6×6 dimensions plus
   obstacle layout. Start and goal do not create a new environment identity.
3. Reject any generated layout whose legacy `ppnl_<sha256>` identity or layout
   hash appears in the historical scan.
4. Do not use any model predictions, checkpoints, prompts, or scores to create
   or filter these examples.
5. Generate into a new, access-controlled directory outside all Git checkouts.
   The seed, JSONL labels, and private manifest must not be committed to this
   public repository before blind evaluation is complete.
6. Freeze model/checkpoint/configuration hashes separately before model runs.
   This preparation script does not run models.

## Construction

- 6×6 grids; obstacle-count sampling follows the prior 163-base held-out pilot
  distribution (1:6, 2:34, 3:34, 4:46, 5:43) as a design reference.
- 162 distinct layouts; start/goal sampled from free cells; unreachable maps
  are rejected using BFS.
- Store both a shortest path and a feasible non-optimal path.
- ID: one failed mutation from the established four corruption types.
- OOD: two independent single mutations at distinct positions; both edits must
  be independently failing, the combined plan must be fully executed, remain
  unsuccessful, and each edit must be observable.
- All path labels are recomputed with the deterministic Executor.

## Commands

Install Python 3.10+ (standard library only), then run from this repository:

```bash
python scripts/blind_test_v1.py \
  --legacy-repo /absolute/path/to/AIAA4051_project \
  --output /absolute/path/to/secure-storage/blind_test_v1 \
  --seed <PRIVATE_RANDOM_SEED> \
  --pairs 162
```

The output directory must not already exist and must be outside the legacy
checkout. Keep `manifest.private.json` confidential. The script prints an
aggregate summary but does not print sample rows or the seed.

## Important interpretation

Because this cohort is synthetic, describe it as a newly generated, held-back
synthetic paired evaluation set. Do not describe it as an official PPNL split.
A clean environment-overlap audit is necessary but not sufficient to establish
blindness: restrict access to labels and seed, freeze all model artifacts and
inference settings first, and record who had access and when.

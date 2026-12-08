# Grid AI Final

Collaborative final project repository for the grid path-planning system.

## Collaboration

- `main` is the stable integration branch.
- Members work on dedicated feature branches and merge through pull requests.
- Do not commit model weights, protected evaluation data, or blind-test labels unless the team explicitly approves their release.

## Current preparation

Blind Test v1 preparation is being developed on a dedicated Member A branch. The evaluation dataset and its seed must remain outside this public repository until the blind evaluation is complete.

## Blind Test v1 preparation

See [the protocol](docs/BLIND_TEST_V1_PROTOCOL.md) and the model-independent
[dataset builder](scripts/blind_test_v1.py). This preparation branch does not
contain generated blind-test rows, the private random seed, model checkpoints,
or model evaluation results. Generated artifacts must remain in access-controlled
storage until the blind evaluation is complete.

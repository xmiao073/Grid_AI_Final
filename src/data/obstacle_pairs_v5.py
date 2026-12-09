"""Change the valid half of existing collision pairs, preserving all old negatives."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import shutil

from src.data.environment import environment_id
from src.executor.executor import ACTION_DELTAS, execute_plan
from src.part1.data import read_jsonl
from src.data.obstacle_pair_inputs import ROOT, digest, load_training

BASELINE_TRAIN_SHA = '0bee398831c69bb9aa3ee7ae8f4605230bb076ed583a6fdccf490997efdc3c62'
TARGET_PAIRS = 150


def grid_id(grid, obstacles):
    return environment_id(grid['rows'], grid['cols'], obstacles)


def move_first_obstacle(bad, blocked_ids, rng):
    grid, plan, label = bad['grid'], bad['candidate_plan'], bad['executor_label']
    step = label['first_error_step']
    row, col = label['final_position']
    dr, dc = ACTION_DELTAS[plan[step].strip().lower()]
    collision = row + dr, col + dc
    obstacles = {tuple(cell) for cell in grid['obstacles']}
    remaining = obstacles - {collision}
    cleared = {**grid, 'obstacles': sorted(map(list, remaining))}
    result = execute_plan(cleared, plan)
    if not result['success']:
        return None
    # The new obstacle may be close to the path but must stay off all visited cells.
    reserved = remaining | {collision} | {tuple(cell) for cell in result['trace']}
    choices = [(r, c) for r in range(grid['rows']) for c in range(grid['cols']) if (r, c) not in reserved]
    rng.shuffle(choices)
    for destination in choices:
        moved = sorted(map(list, remaining | {destination}))
        new_id = grid_id(grid, moved)
        if new_id in blocked_ids:
            continue
        new_grid = {**grid, 'obstacles': moved, 'environment_id': new_id}
        new_label = execute_plan(new_grid, plan)
        assert new_label['success']
        return new_grid, new_label, collision, destination
    return None


def label_profile(rows):
    return Counter('valid' if r['executor_label']['success'] else r['executor_label']['reason'] for r in rows)


def recompose(train, splits, heldout_rows, pair_limit=TARGET_PAIRS):
    frozen_train = set(splits['train'])
    heldout = set(splits['dev']) | set(splits['heldout_test'])
    heldout.update(grid_id(r['grid'], r['grid']['obstacles']) for r in heldout_rows)
    for r in train:
        g = r['grid']
        eid = grid_id(g, g['obstacles'])
        if g['environment_id'] != eid or eid not in frozen_train or eid in heldout:
            raise ValueError(f"Unrecognized or held-out source grid: {r['example_id']}")
    blocked_ids = heldout | frozen_train

    groups = defaultdict(list)
    for row in train:
        if row.get('pair_id'):
            groups[row['pair_id']].append(row)
    rng = random.Random(42)
    eligible = []
    for pair_id, rows in sorted(groups.items()):
        if len(rows) != 2:
            raise ValueError(f'Unexpected source pair size for {pair_id}')
        valid = [r for r in rows if r['executor_label']['success']]
        collision = [r for r in rows if r['executor_label']['reason'] == 'obstacle_collision']
        if len(valid) == len(collision) == 1:
            eligible.append((valid[0], collision[0]))
    rng.shuffle(eligible)
    # Use actually generated, unmodified v9 paths first when they can be paired.
    eligible.sort(key=lambda pair: (
        pair[1].get('origin') != 'v9_train_mined',
        bool(pair[1].get('padded_for_length_matching')),
    ))
    replacements = {}
    for old_positive, bad in eligible:
        variant = move_first_obstacle(bad, blocked_ids, rng)
        if variant is None:
            continue
        grid, label, old_cell, new_cell = variant
        blocked_ids.add(grid['environment_id'])
        replacements[old_positive['example_id']] = dict(
            example_id=f"obstacle_pairs_v5::{bad['example_id']}",
            split='train',
            task='verification',
            grid=grid,
            environment_id=grid['environment_id'],
            candidate_plan=bad['candidate_plan'],
            executor_label=label,
            pair_id=bad['pair_id'],
            base_sample_id=bad['base_sample_id'],
            origin='moved_obstacle_counterfactual',
            source_collision_id=bad['example_id'],
            source_collision_environment=bad['grid']['environment_id'],
            source_collision_origin=bad.get('origin'),
            source_collision_step=bad['executor_label']['first_error_step'],
            replaced_valid_id=old_positive['example_id'],
            moved_obstacle_from=old_cell,
            moved_obstacle_to=new_cell,
        )
        if len(replacements) == pair_limit:
            break

    rewritten = [replacements.get(r['example_id'], r) for r in train]
    if not replacements:
        raise ValueError('No usable same-path collision pair in the source data')
    assert len({r['example_id'] for r in rewritten}) == len(train)
    assert label_profile(rewritten) == label_profile(train)
    for new in replacements.values():
        old = next(r for r in groups[new['pair_id']] if r['example_id'] == new['source_collision_id'])
        assert old['candidate_plan'] == new['candidate_plan']
        assert old['grid']['start'] == new['grid']['start'] and old['grid']['goal'] == new['grid']['goal']
        old_cells = {tuple(c) for c in old['grid']['obstacles']}
        new_cells = {tuple(c) for c in new['grid']['obstacles']}
        assert len(old_cells - new_cells) == len(new_cells - old_cells) == 1
        assert execute_plan(new['grid'], new['candidate_plan'])['success']
    summary = dict(target_pairs=pair_limit, counterfactual_pairs=len(replacements),
                   counterfactual_rows=2*len(replacements),
                   pair_source_origins=dict(Counter(r['source_collision_origin'] for r in replacements.values())),
                   train_labels=dict(label_profile(rewritten)),
                   train_rows=len(rewritten),
                   retained_v9_rows=sum(r.get('origin') == 'v9_train_mined' for r in rewritten),
                   excluded_dev_test_environment_count=len(heldout))
    return rewritten, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument("--reference-dir", type=Path, default=ROOT,
                        help="Directory containing original environment_splits and archive JSONL inputs")
    args = parser.parse_args()
    source_train = args.source / 'verification_train.jsonl'
    if digest(source_train) != BASELINE_TRAIN_SHA:
        raise ValueError('Use the original mixed Train from job 884692 for the data-only comparison')
    load_training(args.source, args.reference_dir)
    splits = json.loads((args.reference_dir / 'environment_splits.json').read_text(encoding='utf-8'))
    heldout = [r for name in ('hard', 'natural') for r in read_jsonl(args.reference_dir / f'archive_{name}.jsonl')]
    train, summary = recompose(read_jsonl(source_train), splits, heldout)
    args.output.mkdir(parents=True, exist_ok=False)
    train_path, dev_path = (args.output / f'verification_{split}.jsonl' for split in ('train', 'dev'))
    train_path.write_bytes(''.join(json.dumps(r, sort_keys=True)+'\n' for r in train).encode('utf-8'))
    shutil.copyfile(args.source / 'verification_dev.jsonl', dev_path)
    manifest = dict(protocol='obstacle_pairs_v5', source_train_sha256=BASELINE_TRAIN_SHA,
                    source_split_sha256=digest(args.reference_dir / 'environment_splits.json'),
                    sha256={p.name: digest(p) for p in (train_path, dev_path)}, **summary)
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()

"""Read frozen candidate paths and reconstruct reference labels for scoring."""
import hashlib
import json
from pathlib import Path

from src.executor.executor import execute_plan
from src.part1.data import read_jsonl, verification_target

ROOT = Path(__file__).resolve().parents[2] / "data" / "obstacle_pairs_v5" / "build_inputs"


def digest(path):
    with Path(path).open('rb') as handle:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def case(row):
    grid, plan = row['grid'], row['candidate_plan']
    label = execute_plan(grid, plan)
    if 'executor_label' in row and label != row['executor_label']:
        raise ValueError(f"executor label mismatch: {row['example_id']}")
    return dict(grid=grid, candidate_plan=plan, example_id=row['example_id'],
                pair_id=row.get('pair_id'), base_sample_id=row['base_sample_id'],
                executor_label=label,
                target_text=verification_target(label))


def load_training(data, reference_dir=ROOT):
    manifest = json.loads((data / 'manifest.json').read_text(encoding='utf-8'))
    splits = []
    for split, expected in [('train', 1000), ('dev', 50)]:
        file = data / f'verification_{split}.jsonl'
        if digest(file) != manifest['sha256'][file.name]:
            raise ValueError(f'data hash differs from source manifest: {file}')
        rows = read_jsonl(file)
        if len(rows) != expected or any(r['split'] != split for r in rows):
            raise ValueError(f'unexpected {split} data')
        splits.append([case(r) for r in rows])
    train, dev = splits
    if {r['grid']['environment_id'] for r in train} & {r['grid']['environment_id'] for r in dev}:
        raise ValueError('Train and Dev environments overlap')
    archived = read_jsonl(reference_dir / 'archive_hard.jsonl')
    if [case(r) for r in archived] != dev:
        raise ValueError('Dev cases differ from the frozen v2 comparison')
    return train, dev

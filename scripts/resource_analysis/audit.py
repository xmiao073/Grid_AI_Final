"""Aggregate only. Run from the authorized V6 archive root."""
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer
from src.models.text_verifier_v9 import encode, trace_checks
from src.executor.executor import execute_plan

out, replay = map(Path, sys.argv[1:])
out.mkdir(exist_ok=True)
root = Path('results/repair_v6_resume')
checkpoint = root / 'checkpoint-final'


def digest(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
        return h.hexdigest()


def rows(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def save(name, records):
    with (out / name).open('w') as f:
        writer = csv.DictWriter(f, lineterminator="\n", fieldnames=dict.fromkeys(k for r in records for k in r))
        writer.writeheader()
        writer.writerows(records)


sha = digest(checkpoint / 'model.safetensors')
assert sha == 'aaa1a63abf0da7fa18c972113f002f42b11d7538c77d179cef308e6d416ebbea'
report = json.loads((root / 'run_report.json').read_text())
tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
gen = Path(report['model_load_source'])
base = AutoTokenizer.from_pretrained(next(Path('../hf_cache_project6/hub/models--google--flan-t5-base/snapshots').glob('7bcac57*')), local_files_only=True)
for p in (gen, Path('artifacts/verifier_v7/checkpoint-best')):
    assert digest(p/'tokenizer.json') == digest(checkpoint/'tokenizer.json')
assert digest(gen/'model.safetensors') == report['base_model_weights_sha256']
for split in ('dev', 'train'):
    path = Path(f'data/repair_v6_resume/repair_{split}.jsonl')
    assert digest(path) == report[split+'_sha256']
    train = rows(path)
    assert len(train) == report[split+'_count']
assert (report['batch_size'], report['completed_steps'], report['epochs']) == (1, 375, 3)
stats = dict(checkpoint_sha256=sha, evidence='Recomputed from archived artifacts',
             train_examples=len(train), actual_epochs=3, sample_presentations=1500,
             padding_tokens=0, truncated_records=0, transformers=transformers.__version__,
             policy='No truncation. Per epoch includes EOS. Raw excludes special tokens.')
for side in ('input', 'target'):
    texts = [r[side+'_text'] for r in train]
    ids = tok(**{'text' if side == 'input' else 'text_target': texts}, truncation=False).input_ids
    lengths = list(map(len, ids))
    assert max(lengths) == report['train_lengths'][f'max_{side}_tokens']
    stats[side] = dict(raw=sum(map(len, tok(texts, add_special_tokens=False).input_ids)),
                       per_epoch=sum(lengths), cumulative=sum(lengths)*3,
                       mean=np.mean(lengths), median=np.median(lengths),
                       p95=np.percentile(lengths, 95), maximum=max(lengths))
(out/'training_token_cost.json').write_text(json.dumps(stats, indent=2)+'\n')
print(stats, torch.__version__)


def tokens(text, special=True):
    return len(tok(text, add_special_tokens=special).input_ids)


def verifier(data):
    cache = set()
    movement = coordinate = calls = 0
    for row in data:
        grid, plan = row['grid'], row['candidate_plan']
        movement += len(encode(tok, grid, plan)[0])
        tags = row['branches']['self_feedback']['verification']['trace']['movement_tags']
        groups, goal, _ = trace_checks(grid, plan, tags)
        pairs = {p for group in groups for p in group}
        if goal is not None:
            pairs.add(goal)
        missing = pairs - cache
        cache.update(missing)
        calls += math.ceil(len(missing)/24)
        for a, b in missing:
            coordinate += len(base(f'Are coordinates {a} and {b} exactly the same? Answer yes or no.').input_ids)
    return dict(movement_tokens=movement, coordinate_tokens=coordinate,
                coordinate_pairs=len(cache), coordinate_calls=calls)


def executor(data):
    def run():
        for row in data:
            execute_plan(row['grid'], row['candidate_plan'])
    run()
    durations = []
    for _ in range(30):
        start = time.process_time_ns()
        run()
        durations.append((time.process_time_ns()-start)/1e6)
    return dict(cpu_ms_mean=np.mean(durations), cpu_ms_sd=np.std(durations, ddof=1))


components = []
live = []
hashes = ['40692d4e0fc56c506cfb98af54015b8a6aa96e4f2aa413442fe17e78eac14837',
          'c3bc7ce0cb8750227676fcb527e9a8ab8246998ea0a4b6c4748f35e1d47083c0',
          '77a6f241972942a8b9b55d486f19de25b5afaee6afa6ef404bc11970e3cadb17']
for split, expected in zip(['generation', 'id', 'ood'], hashes):
    archive = Path(f'results/pipeline_v6_live_{split}/records.jsonl')
    assert digest(archive) == expected
    data = rows(archive)
    assert len(data) == 162
    v = verifier(data)
    components.append(dict(split=split, **v, movement_calls=162, **executor(data)))
    print(split, components[-1])
    if split != 'generation':
        continue
    gi = sum(tokens(x['generation']['prompt']) for x in data)
    go = sum(tokens(x['generation']['raw_output'], False) for x in data)
    for c in ('direct', 'self_feedback', 'executor_feedback'):
        branches = [x['branches'][c] for x in data]
        repairs = [x['repair'] for x in branches if x['repair'] and x['repair'].get('prompt') and not x['repair'].get('already_at_goal')]
        ri = sum(tokens(x['prompt']) for x in repairs)
        ro = sum(tokens(x['raw_output'], False) for x in repairs)
        vi = v['movement_tokens'] + v['coordinate_tokens'] if c == 'self_feedback' else 0
        vc = 162 + v['coordinate_calls'] if vi else 0
        live.append(dict(condition=c, cases=162, successes=sum(b['final_result']['success'] for b in branches),
                         repair_calls=len(repairs), generator_input=gi, generator_output_est=go,
                         verifier_input=vi, verifier_calls=vc, repair_input=ri, repair_output_est=ro,
                         total_input=gi+vi+ri, total_output_est=go+ro, neural_calls=162+vc+len(repairs),
                         evidence='Recomputed from archived artifacts; retokenized estimate for output'))
        print(live[-1])
save('components.csv', components)
save('pipeline.csv', live)

if not (replay/'records.jsonl').exists():
    sys.exit(0)
all_rows = rows(replay/'records.jsonl')
print('Replay SHA256', digest(replay/'records.jsonl'))
results = []
rng = np.random.default_rng(42)
for split, label in [('id_single_error', 'ID'), ('ood_double_error', 'OOD')]:
    group = [x for x in all_rows if x['split'] == split]
    archived = rows(Path(f'results/pipeline_v6_live_{label.lower()}/records.jsonl'))
    assert len(group) == 162
    assert all(x['base_sample_id'] == y['base_sample_id'] and x['candidate_plan'] == y['candidate_plan']
               for x, y in zip(group, archived, strict=True))
    idx = rng.integers(0, 162, (10000, 162))
    for condition in ('no_feedback', 'self_feedback', 'executor_feedback'):
        branches = [x['branches'][condition] for x in group]
        calls = [b for b in branches if b['attempted']]
        inputs = np.array([tokens(b['prompt']) if b['attempted'] else 0 for b in branches])
        outputs = np.array([tokens(b['raw_output'], False) if b['attempted'] else 0 for b in branches])
        if condition == 'no_feedback':
            baseline = outputs
        reduction = 100*(1-outputs[idx].sum(1)/baseline[idx].sum(1))
        row = dict(experiment='controlled', split=label, condition=condition, cases=162,
                   successes=sum(b['final_result']['success'] for b in branches),
                   repair_attempts=len(calls), logical_model_calls=len(calls),
                   mean_retained_prefix=np.mean([len(b['prefix']) for b in calls]),
                   mean_parsed_suffix=np.mean([max(0,len(b['repaired_plan'])-len(b['prefix'])) for b in calls]),
                   parse_failures=sum(not b['parse_success'] for b in calls),
                   token_evidence='Supplementary CPU replay; selected output retokenized estimate')
        for name, values in [('input', inputs), ('generated', outputs)]:
            row.update({f'{stat}_{name}_tokens': val for stat, val in
                        [('total', values.sum()), ('mean', values.mean()), ('median', np.median(values)),
                         ('p95', np.percentile(values, 95))]})
        row.update(reduction_pct=100*(1-outputs.sum()/baseline.sum()),
                   ci_low=np.percentile(reduction, 2.5), ci_high=np.percentile(reduction, 97.5))
        results.append(row)
        print(label, condition, row['successes'], inputs.sum(), outputs.sum(), row['reduction_pct'])
save('inference_token_cost.csv', results)

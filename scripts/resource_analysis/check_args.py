"""Read scalar metadata without executing pickle code."""
import hashlib
import pickletools
import zipfile
from pathlib import Path

path = Path('results/repair_v6_resume/checkpoint-final/training_args.bin')
assert hashlib.sha256(path.read_bytes()).hexdigest() == '4e239a7ec05e852f3e8bd5a7c0f74087f28599e9daee6a525e28de7098da5e2f'
with zipfile.ZipFile(path) as z:
    ops = list(pickletools.genops(z.read(next(k for k in z.namelist() if k.endswith('data.pkl')))))
for field in ['_n_gpu', 'num_processes', 'per_device_train_batch_size', 'gradient_accumulation_steps', 'bf16']:
    i = next(i for i, (_, value, _) in enumerate(ops) if value == field)
    op, value, _ = ops[i+2]
    assert op.name in ('BININT1', 'NEWTRUE')
    print(field, True if op.name == 'NEWTRUE' else value)

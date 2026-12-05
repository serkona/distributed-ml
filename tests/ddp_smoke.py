import copy
from datetime import timedelta
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from models import make_model

torch.set_num_threads(2)
rank, world = int(os.getenv('RANK', 0)), int(os.getenv('WORLD_SIZE', 1))
dist.init_process_group('gloo', timeout=timedelta(seconds=90))
probe = torch.tensor(1.0)
dist.all_reduce(probe)
assert probe.item() == world
metadata = {'vocab_size': 32, 'linear_features': 16}
config = json.loads(Path('configs/pilot.json').read_text())


def batch(ids):
    tokens = (torch.arange(8)[None, :] + ids[:, None]) % 30 + 1
    return {'tokens': tokens, 'lengths': torch.full((len(ids),), 8),
            'indices': torch.stack((ids % 16, (ids + 3) % 16), dim=1).flatten(),
            'offsets': torch.arange(len(ids)) * 2,
            'values': torch.tensor([1.0, 0.5]).repeat(len(ids))}


results = []
for name in ('linear', 'mean_mlp', 'text_cnn'):
    torch.manual_seed(17)
    reference = make_model(name, metadata, config['models'][name])
    distributed = DistributedDataParallel(copy.deepcopy(reference), device_ids=None)
    whole = torch.arange(8)
    selected = whole[rank::world]
    objective = torch.nn.BCEWithLogitsLoss()
    opt1 = torch.optim.SGD(reference.parameters(), lr=0.03)
    opt2 = torch.optim.SGD(distributed.parameters(), lr=0.03)
    objective(reference(batch(whole)), (whole % 2).float()).backward()
    opt1.step()
    objective(distributed(batch(selected)), (selected % 2).float()).backward()
    opt2.step()
    differences = []
    for expected, actual in zip(reference.parameters(), distributed.module.parameters()):
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
        differences.append((actual - expected).abs().max().item())
    results.append({'model': name, 'max_parameter_difference': max(differences)})
print(json.dumps({'rank': rank, 'world_size': world, 'tests': results, 'passed': True}), flush=True)
dist.destroy_process_group()

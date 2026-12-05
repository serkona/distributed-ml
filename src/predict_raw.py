import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
import torch.distributed as dist

from models import make_model
from prepare import tokenize
from run import Monitor, barrier, metrics, worst

started = time.perf_counter()
parser = argparse.ArgumentParser()
parser.add_argument('--model', required=True)
parser.add_argument('--checkpoint', required=True)
parser.add_argument('--data', default='data/processed/pilot')
parser.add_argument('--out', required=True)
parser.add_argument('--repeats', type=int, default=3)
args = parser.parse_args()
rank, world = int(os.getenv('RANK', 0)), int(os.getenv('WORLD_SIZE', 1))
out, data = Path(args.out), Path(args.data)
out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(8)
torch.set_num_interop_threads(1)
if world > 1:
    dist.init_process_group('gloo', timeout=timedelta(minutes=5))
monitor = Monitor(out / f'resources-rank{rank}.jsonl')
saved = torch.load(args.checkpoint, weights_only=True)
assert saved['model_name'] == args.model
metadata = json.loads((data / 'metadata.json').read_text())
assert saved['metadata']['dataset_id'] == metadata['dataset_id']
model = make_model(args.model, metadata, saved['settings'])
model.load_state_dict(saved['model'])
model.eval()
config = saved['config']
local_batch = config['global_batch'] // world
labels = np.load(data / 'test_labels.npy')
vocab = json.loads((data / 'vocab.json').read_text())
if args.model == 'linear':
    names = json.loads((data / 'linear_features.json').read_text())
    vectorizer = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                                ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32,
                                vocabulary={f: i for i, f in enumerate(names)})
    vectorizer.fit(['good review', 'bad review', 'average review'])
    vectorizer.idf_ = np.load(data / 'linear_idf.npy')


@torch.inference_mode()
def predict_batch(indexes, texts, probabilities, counters):
    t = time.perf_counter()
    sequences = [tokenize(text)[:config['max_length']] for text in texts]
    counters['tokenize_seconds'] += time.perf_counter() - t
    t = time.perf_counter()
    if args.model == 'linear':
        matrix = vectorizer.transform(' '.join(words) for words in sequences)
        batch = {'indices': torch.from_numpy(matrix.indices.astype(np.int64)),
                 'offsets': torch.from_numpy(matrix.indptr[:-1].astype(np.int64)),
                 'values': torch.from_numpy(matrix.data)}
    else:
        lengths = np.array([max(1, len(words)) for words in sequences], dtype=np.int64)
        encoded = np.zeros((len(texts), max(5, int(lengths.max()))), dtype=np.int64)
        for i, words in enumerate(sequences):
            values = [vocab.get(w, 1) for w in words] or [1]
            encoded[i, :len(values)] = values
        batch = {'tokens': torch.from_numpy(encoded), 'lengths': torch.from_numpy(lengths)}
    counters['feature_seconds'] += time.perf_counter() - t
    t = time.perf_counter()
    probabilities[indexes] = torch.sigmoid(model(batch))
    counters['model_seconds'] += time.perf_counter() - t


timings = []
startup = time.perf_counter() - started
for repeat in range(args.repeats):
    probabilities = torch.zeros(len(labels), dtype=torch.float32)
    counters = {k: 0.0 for k in ['tokenize_seconds', 'feature_seconds', 'model_seconds']}
    indexes, texts = [], []
    barrier(world)
    t = time.perf_counter()
    with (data / 'test.jsonl').open() as f:
        for i, line in enumerate(f):
            if i % world != rank:
                continue
            row = json.loads(line)
            indexes.append(i)
            texts.append(row['text'])
            if len(texts) == local_batch:
                predict_batch(indexes, texts, probabilities, counters)
                indexes, texts = [], []
    if texts:
        predict_batch(indexes, texts, probabilities, counters)
    if world > 1:
        dist.all_reduce(probabilities)
    seconds = worst(time.perf_counter() - t, world)
    timing = {'seconds': seconds, 'examples_per_second': len(labels) / seconds,
              'local_components': counters}
    timings.append(timing)
    if rank == 0:
        print(json.dumps({'repeat': repeat + 1, **timing}), flush=True)
result = {'model': args.model, 'mode': 'inference_raw', 'world_size': world, 'rank': rank,
          'global_batch': config['global_batch'], 'local_batch': local_batch,
          'dataset_id': metadata['dataset_id'], 'config': config,
          'checkpoint_sha256': hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
          'examples': len(labels), 'timings': timings,
          'median_seconds': float(np.median([r['seconds'] for r in timings])),
          'startup_seconds': startup, 'test': metrics(labels, probabilities.numpy())}
if rank == 0:
    cached = np.load(Path(args.checkpoint).parent / 'test_probabilities.npy')
    result['max_difference_from_prepared_input'] = float(np.max(np.abs(cached - probabilities.numpy())))
    assert result['max_difference_from_prepared_input'] < 1e-4, 'Raw/prepared predictions disagree'
    t = time.perf_counter()
    np.save(out / 'test_probabilities.npy', probabilities.numpy())
    result['output_write_seconds'] = time.perf_counter() - t
barrier(world)
result['process_seconds'] = time.perf_counter() - started
result['resources'] = monitor.finish()
(out / f'result-rank{rank}.json').write_text(json.dumps(result, indent=2))
if rank == 0:
    (out / 'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({'completed': True, 'model': args.model, 'mode': 'inference_raw', 'world_size': world}), flush=True)
if world > 1:
    dist.destroy_process_group()

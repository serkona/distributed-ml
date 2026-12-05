import argparse
from datetime import timedelta
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
import torch.distributed as dist

from models import make_model
from prepare import tokenize


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--features', required=True)
    parser.add_argument('--input', required=True, help='JSONL objects with a text field and optional id')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    rank, world = int(os.getenv('RANK', 0)), int(os.getenv('WORLD_SIZE', 1))
    saved = torch.load(args.checkpoint, weights_only=True)
    config, metadata = saved['config'], saved['metadata']
    torch.set_num_threads(config['threads_per_node'])
    torch.set_num_interop_threads(1)
    features = Path(args.features)
    feature_metadata = json.loads((features / 'metadata.json').read_text())
    allowed = {metadata['dataset_id'], metadata.get('frozen_features_dataset_id')}
    if feature_metadata['dataset_id'] not in allowed:
        raise ValueError('Features do not match the training checkpoint')
    feature_manifest = json.loads((features / 'checksums.json').read_text())
    feature_names = ['vocab.json', 'linear_features.json', 'linear_idf.npy']
    for name in feature_names:
        if file_hash(features / name) != feature_manifest[name]:
            raise ValueError('Feature file checksum mismatch: ' + name)
    if world > 1:
        dist.init_process_group('gloo', timeout=timedelta(minutes=5))
        identity = [file_hash(args.input), file_hash(args.checkpoint),
                    *[file_hash(features / name) for name in feature_names]]
        peers = [None] * world
        dist.all_gather_object(peers, identity)
        if not all(peer == identity for peer in peers):
            raise ValueError('Input, weights, or features differ between nodes')
    model = make_model(saved['model_name'], metadata, saved['settings'])
    model.load_state_dict(saved['model'])
    model.eval()
    vocab = json.loads((features / 'vocab.json').read_text())
    if saved['model_name'] == 'linear':
        names = json.loads((features / 'linear_features.json').read_text())
        vectorizer = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                                    ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32,
                                    vocabulary={f: i for i, f in enumerate(names)})
        vectorizer.fit(['good review', 'bad review', 'average review'])
        vectorizer.idf_ = np.load(features / 'linear_idf.npy')
    target = None
    if rank == 0:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        target = Path(args.output).open('w')
    processed = 0
    try:
        with Path(args.input).open() as source, torch.inference_mode():
            while True:
                lines = list(itertools.islice(source, config['global_batch']))
                if not lines:
                    break
                rows = [json.loads(line) for line in lines]
                indexes = np.arange(rank, len(rows), world)
                probabilities = torch.zeros(len(rows), dtype=torch.float32)
                if len(indexes):
                    words = [tokenize(rows[i]['text'])[:config['max_length']] for i in indexes]
                    if saved['model_name'] == 'linear':
                        matrix = vectorizer.transform(' '.join(w) for w in words)
                        batch = {'indices': torch.from_numpy(matrix.indices.astype(np.int64)),
                                 'offsets': torch.from_numpy(matrix.indptr[:-1].astype(np.int64)),
                                 'values': torch.from_numpy(matrix.data)}
                    else:
                        lengths = np.array([max(1, len(w)) for w in words], dtype=np.int64)
                        tokens = np.zeros((len(words), max(5, int(lengths.max()))), dtype=np.int64)
                        for i, sequence in enumerate(words):
                            values = [vocab.get(w, 1) for w in sequence] or [1]
                            tokens[i, :len(values)] = values
                        batch = {'tokens': torch.from_numpy(tokens), 'lengths': torch.from_numpy(lengths)}
                    probabilities[indexes] = torch.sigmoid(model(batch))
                if world > 1:
                    dist.all_reduce(probabilities)
                if rank == 0:
                    for offset, (row, probability) in enumerate(zip(rows, probabilities.tolist())):
                        target.write(json.dumps({'id': row.get('id', processed + offset),
                                                 'label': 'positive' if probability >= 0.5 else 'negative',
                                                 'positive_probability': probability}, ensure_ascii=False) + '\n')
                processed += len(rows)
    finally:
        if target:
            target.close()
        if world > 1:
            dist.destroy_process_group()
    if rank == 0:
        print(json.dumps({'predictions': processed, 'nodes': world, 'output': args.output}))


if __name__ == '__main__':
    main()

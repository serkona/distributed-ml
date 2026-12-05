from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from prepare import digest, records, tokenize

pilot = Path('data/processed/pilot')
out = Path('data/processed/full')
archive = Path('data/raw/amazonreviews.zip')
out.mkdir(parents=True, exist_ok=True)
config = json.loads(Path('configs/pilot.json').read_text())
start = time.monotonic()
test_hashes = {digest(r['text']) for r in records(archive, 'test.ft.txt.bz2')}
size = json.loads((pilot / 'audit.json').read_text())['train_rows']
eligible = np.zeros(size, dtype=bool)
labels = np.zeros(size, dtype=np.int8)
priority = np.zeros(size, dtype=np.uint64)
seen = {}
for row in records(archive, 'train.ft.txt.bz2'):
    i, label, h = row['id'], row['label'], digest(row['text'])
    labels[i] = label
    if h in test_hashes:
        continue
    if h in seen:
        first = seen[h]
        if labels[first] != label:
            eligible[first] = False
        continue
    seen[h] = i
    priority[i] = int.from_bytes(h[8:], 'little')
    eligible[i] = int.from_bytes(h[:8], 'little') % 36 != 0
    if i % 500000 == 0:
        print('Scanned', i, flush=True)
ordered = []
for label in (0, 1):
    ids = np.flatnonzero(eligible & (labels == label))
    ordered.append(ids[np.argsort(priority[ids], kind='stable')])
per_class = min(map(len, ordered))
ids = np.column_stack([a[:per_class] for a in ordered]).ravel()
n = len(ids)
pilot_ids = np.load(pilot / 'train_ids.npy')
assert np.array_equal(np.sort(ids[:len(pilot_ids)]), np.sort(pilot_ids)), 'Pilot is not the exact nested subset'
positions = np.full(size, -1, dtype=np.int32)
positions[ids] = np.arange(n)
np.save(out / 'train_ids.npy', ids)
np.save(out / 'train_labels.npy', labels[ids].astype(np.int64))
del seen, priority, labels, eligible, test_hashes, ordered
print('Eligible balanced training rows:', n, flush=True)
vocab = json.loads((pilot / 'vocab.json').read_text())
features = json.loads((pilot / 'linear_features.json').read_text())
vectorizer = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                            ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32,
                            vocabulary={f: i for i, f in enumerate(features)})
vectorizer.fit(['good review', 'bad review', 'average review'])
vectorizer.idf_ = np.load(pilot / 'linear_idf.npy')
tokens_out = np.lib.format.open_memmap(out / 'train_tokens.npy', mode='w+', dtype=np.int32,
                                      shape=(n, config['max_length']))
lengths_out = np.lib.format.open_memmap(out / 'train_lengths.npy', mode='w+', dtype=np.int32, shape=(n,))
original_out = np.lib.format.open_memmap(out / 'train_original_lengths.npy', mode='w+', dtype=np.int32, shape=(n,))
chunks, chunk_positions = [], []
texts, target_positions = [], []
processed = 0
for row in records(archive, 'train.ft.txt.bz2'):
    target = positions[row['id']]
    if target < 0:
        continue
    words = tokenize(row['text'])
    original_out[target] = len(words)
    words = words[:config['max_length']]
    encoded = [vocab.get(w, 1) for w in words] or [1]
    tokens_out[target, :len(encoded)] = encoded
    lengths_out[target] = len(encoded)
    texts.append(' '.join(words))
    target_positions.append(target)
    processed += 1
    if len(texts) >= 25000:
        chunks.append(vectorizer.transform(texts))
        chunk_positions.extend(target_positions)
        texts, target_positions = [], []
        if processed % 250000 == 0:
            print('Encoded', processed, flush=True)
if texts:
    chunks.append(vectorizer.transform(texts))
    chunk_positions.extend(target_positions)
for array in (tokens_out, lengths_out, original_out):
    array.flush()
matrix = sparse.vstack(chunks, format='csr')
del chunks
matrix = matrix[np.argsort(np.asarray(chunk_positions))]
sparse.save_npz(out / 'train_linear.npz', matrix, compressed=False)
samples = np.arange(0, len(pilot_ids), 1000)
full_rows = positions[pilot_ids[samples]]
assert np.array_equal(tokens_out[full_rows], np.load(pilot / 'train_tokens.npy', mmap_mode='r')[samples])
delta = matrix[full_rows] - sparse.load_npz(pilot / 'train_linear.npz')[samples]
assert delta.nnz == 0 or np.max(np.abs(delta.data)) < 1e-6
for path in pilot.iterdir():
    if path.name.startswith(('test', 'validation')) or path.name in ('vocab.json', 'linear_features.json', 'linear_idf.npy'):
        if not (out / path.name).exists():
            os.link(path, out / path.name)
config.update(stage='full', train_size=n)
Path('configs/full.json').write_text(json.dumps(config, indent=2) + '\n')
meta = json.loads((pilot / 'metadata.json').read_text())
meta.update(config=config, feature_seconds=time.monotonic() - start,
            frozen_features_dataset_id=meta['dataset_id'],
            note='Balanced full training pool. First 200000 rows contain exactly the pilot examples. Vocabulary and IDF are frozen from the pilot; validation and test are unchanged.')
meta['splits']['train'] = {'rows': n, 'classes': [per_class, per_class],
                          'length_percentiles': np.percentile(original_out, [50, 90, 95, 99]).tolist(),
                          'truncated_fraction': float(np.mean(original_out > config['max_length'])),
                          'empty_tokenized_rows': int(np.sum(original_out == 0)), 'linear_nnz': matrix.nnz}
checksums = {}
for path in sorted(out.iterdir()):
    if path.name in ('metadata.json', 'checksums.json'):
        continue
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    checksums[path.name] = h.hexdigest()
(out / 'checksums.json').write_text(json.dumps(checksums, indent=2))
meta['dataset_id'] = hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()
(out / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
print(json.dumps({'ready': True, 'rows': n, 'seconds': time.monotonic() - start, 'dataset_id': meta['dataset_id']}), flush=True)

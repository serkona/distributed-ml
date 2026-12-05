import argparse
import bz2
from collections import Counter
import hashlib
import heapq
import io
import json
from pathlib import Path
import re
import time
import zipfile

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[!?]")


def tokenize(text):
    return TOKEN.findall(text.lower())


def digest(text):
    return hashlib.blake2b(' '.join(text.lower().split()).encode(), digest_size=16).digest()


def records(archive, member):
    with zipfile.ZipFile(archive) as z, z.open(member) as compressed:
        with io.TextIOWrapper(bz2.BZ2File(compressed), encoding='utf-8') as lines:
            for i, line in enumerate(lines):
                label, text = line.rstrip('\n').split(' ', 1)
                if label not in ('__label__1', '__label__2'):
                    raise ValueError(f'Invalid label at {member}:{i}')
                yield {'id': i, 'label': int(label[-1]) - 1, 'text': text}


def select_data(archive, out, config):
    start = time.monotonic()
    test_hashes = {}
    audit = {'test_rows': 0, 'test_classes': [0, 0], 'test_duplicate_rows': 0,
             'test_conflicting_hashes': 0, 'train_rows': 0, 'train_classes': [0, 0],
             'train_duplicate_rows': 0, 'train_rows_matching_test': 0}
    test_conflicts = set()
    with (out / 'test.jsonl').open('w') as target:
        for row in records(archive, 'test.ft.txt.bz2'):
            h, label = digest(row['text']), row['label']
            if h in test_hashes:
                audit['test_duplicate_rows'] += 1
                if test_hashes[h] != label:
                    test_conflicts.add(h)
            test_hashes[h] = label
            audit['test_rows'] += 1
            audit['test_classes'][label] += 1
            target.write(json.dumps(row, ensure_ascii=False) + '\n')
    audit['test_conflicting_hashes'] = len(test_conflicts)
    print('Test scanned:', audit['test_rows'], flush=True)
    targets = {'train': config['train_size'] // 2, 'validation': config['validation_size'] // 2}
    heaps = {(part, label): [] for part in targets for label in (0, 1)}
    seen, conflicts = {}, set()
    pools = Counter()
    for row in records(archive, 'train.ft.txt.bz2'):
        h, label = digest(row['text']), row['label']
        audit['train_rows'] += 1
        audit['train_classes'][label] += 1
        if h in test_hashes:
            audit['train_rows_matching_test'] += 1
            continue
        if h in seen:
            audit['train_duplicate_rows'] += 1
            if seen[h] != label:
                conflicts.add(h)
            continue
        seen[h] = label
        part = 'validation' if int.from_bytes(h[:8], 'little') % 36 == 0 else 'train'
        priority = int.from_bytes(h[8:], 'little')
        pools[(part, label)] += 1
        heap = heaps[(part, label)]
        item = (-priority, row['id'], h, row)
        if len(heap) < targets[part] + 2000:
            heapq.heappush(heap, item)
        elif priority < -heap[0][0]:
            heapq.heapreplace(heap, item)
        if audit['train_rows'] % 500000 == 0:
            print('Train scanned:', audit['train_rows'], flush=True)
    audit['train_conflicting_hashes'] = len(conflicts)
    for part, target_count in targets.items():
        selected = []
        for label in (0, 1):
            candidates = sorted(heaps[(part, label)], key=lambda x: (-x[0], x[1]))
            candidates = [x for x in candidates if x[2] not in conflicts][:target_count]
            if len(candidates) != target_count:
                raise ValueError('Insufficient valid samples')
            selected.extend(x[3] for x in candidates)
        np.random.default_rng(config['seed']).shuffle(selected)
        with (out / (part + '.jsonl')).open('w') as f:
            for row in selected:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        audit[part + '_selected_rows'] = len(selected)
    audit['candidate_pool_sizes'] = {f'{p}_{c}': n for (p, c), n in pools.items()}
    audit['selection_seconds'] = time.monotonic() - start
    audit['duplicate_key'] = 'blake2b-128 of lowercased whitespace-normalized full text'
    audit['policy'] = 'Official test retained; train/test overlaps and conflicting training groups excluded; train deduplicated.'
    (out / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')


def load_rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def features(out, config):
    start = time.monotonic()
    train = load_rows(out / 'train.jsonl')
    texts = [' '.join(tokenize(r['text'])[:config['max_length']]) for r in train]
    counts = Counter(w for t in texts for w in t.split())
    vocab = {'<pad>': 0, '<unk>': 1}
    vocab.update({word: i + 2 for i, (word, _) in enumerate(counts.most_common(config['vocab_size'] - 2))})
    (out / 'vocab.json').write_text(json.dumps(vocab, ensure_ascii=False))
    vectorizer = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                                ngram_range=(1, 2), min_df=3, max_features=config['linear_features'],
                                sublinear_tf=True, dtype=np.float32)
    vectorizer.fit(texts)
    (out / 'linear_features.json').write_text(json.dumps(vectorizer.get_feature_names_out().tolist()))
    np.save(out / 'linear_idf.npy', vectorizer.idf_)
    stats = {}
    for part in ('train', 'validation', 'test'):
        rows = train if part == 'train' else load_rows(out / (part + '.jsonl'))
        sequences = [tokenize(r['text']) for r in rows]
        original_lengths = np.array([len(s) for s in sequences], dtype=np.int32)
        tokens = np.zeros((len(rows), config['max_length']), dtype=np.int32)
        for i, seq in enumerate(sequences):
            ids = [vocab.get(w, 1) for w in seq[:config['max_length']]] or [1]
            tokens[i, :len(ids)] = ids
        np.save(out / (part + '_tokens.npy'), tokens)
        np.save(out / (part + '_lengths.npy'), np.maximum(1, np.minimum(original_lengths, config['max_length'])))
        np.save(out / (part + '_original_lengths.npy'), original_lengths)
        np.save(out / (part + '_labels.npy'), np.array([r['label'] for r in rows], dtype=np.int64))
        np.save(out / (part + '_ids.npy'), np.array([r['id'] for r in rows], dtype=np.int64))
        matrix = vectorizer.transform(' '.join(seq[:config['max_length']]) for seq in sequences)
        sparse.save_npz(out / (part + '_linear.npz'), matrix, compressed=False)
        stats[part] = {'rows': len(rows), 'classes': np.bincount([r['label'] for r in rows]).tolist(),
                       'length_percentiles': np.percentile(original_lengths, [50, 90, 95, 99]).tolist(),
                       'truncated_fraction': float(np.mean(original_lengths > config['max_length'])),
                       'empty_tokenized_rows': int(np.sum(original_lengths == 0)), 'linear_nnz': matrix.nnz}
        print('Features ready:', part, stats[part], flush=True)
        del rows, sequences, tokens, matrix
    meta = {'config': config, 'vocab_size': len(vocab), 'linear_features': len(vectorizer.vocabulary_),
            'splits': stats, 'feature_seconds': time.monotonic() - start,
            'source': json.loads((out.parent.parent / 'raw/source.json').read_text())}
    checksums = {}
    for path in sorted(out.iterdir()):
        if path.name in ('metadata.json', 'checksums.json'):
            continue
        h = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                h.update(chunk)
        checksums[path.name] = h.hexdigest()
    (out / 'checksums.json').write_text(json.dumps(checksums, indent=2))
    meta['dataset_id'] = hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()
    (out / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/pilot.json')
    parser.add_argument('--archive', default='data/raw/amazonreviews.zip')
    parser.add_argument('--out', default='data/processed/pilot')
    parser.add_argument('--features-only', action='store_true')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path(args.config).read_text())
    if not args.features_only:
        select_data(args.archive, out, config)
    features(out, config)


if __name__ == '__main__':
    main()

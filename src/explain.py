import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import sparse
import torch

from models import make_model
from prepare import tokenize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--data', default='data/processed/pilot')
    args = parser.parse_args()
    run, data = Path(args.run), Path(args.data)
    saved = torch.load(run / 'best.pt', weights_only=True)
    name = saved['model_name']
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    model = make_model(name, saved['metadata'], saved['settings'])
    model.load_state_dict(saved['model'])
    model.eval()
    probabilities = np.load(run / 'test_probabilities.npy')
    labels = np.load(data / 'test_labels.npy')
    lengths = np.load(data / 'test_original_lengths.npy')
    prediction = probabilities >= 0.5
    groups = {'correct_negative': (labels == 0) & ~prediction,
              'correct_positive': (labels == 1) & prediction,
              'false_positive': (labels == 0) & prediction,
              'false_negative': (labels == 1) & ~prediction}
    indexes = []
    rng = np.random.default_rng(42)
    for group, mask in groups.items():
        candidates = np.flatnonzero(mask)
        chosen = rng.choice(candidates, min(4, len(candidates)), replace=False)
        indexes.extend((int(i), group) for i in chosen)
    wanted = dict(indexes)
    rows = {}
    with (data / 'test.jsonl').open() as f:
        for i, line in enumerate(f):
            if i in wanted:
                rows[i] = json.loads(line)
    coefficients = None
    if name == 'linear':
        coefficients = model.coefficients.weight.detach().numpy().ravel()
        features = json.loads((data / 'linear_features.json').read_text())
        train = sparse.load_npz(data / 'train_linear.npz')
        frequency = np.asarray(train.getnnz(axis=0)).ravel()
        with (run / 'linear_coefficients.csv').open('w') as f:
            writer = csv.writer(f)
            writer.writerow(['feature', 'coefficient', 'training_document_frequency'])
            for j in np.argsort(coefficients):
                writer.writerow([features[j], float(coefficients[j]), int(frequency[j])])
        matrix = sparse.load_npz(data / 'test_linear.npz')
    else:
        sequences = np.load(data / 'test_tokens.npy', mmap_mode='r')
        used_lengths = np.load(data / 'test_lengths.npy')
    examples = []
    for i, group in indexes:
        row = rows[i]
        example = {'test_index': i, 'source_id': row['id'], 'group': group,
                   'true_label': int(labels[i]), 'predicted_label': int(prediction[i]),
                   'positive_probability': float(probabilities[i]),
                   'excerpt': ' '.join(row['text'].split()[:20]),
                   'original_tokens': int(lengths[i])}
        if coefficients is not None:
            vector = matrix.getrow(i)
            contribution = vector.data * coefficients[vector.indices]
            order = np.argsort(np.abs(contribution))[::-1][:12]
            example['method'] = 'exact TF-IDF feature contribution to the positive-class logit'
            example['contributions'] = [{'feature': features[int(vector.indices[j])],
                                          'logit_contribution': float(contribution[j])} for j in order]
            logit = contribution.sum() + model.bias.item()
            expected = 1 / (1 + np.exp(-logit))
            assert abs(expected - probabilities[i]) < 2e-5
        else:
            size = int(used_lengths[i])
            tokens = torch.from_numpy(np.array(sequences[i, :max(size, 5)], dtype=np.int64))
            replacements = tokens.repeat(size, 1)
            replacements[torch.arange(size), torch.arange(size)] = 1
            scores = []
            with torch.inference_mode():
                for offset in range(0, size, 128):
                    batch = replacements[offset:offset + 128]
                    scores.extend(torch.sigmoid(model({'tokens': batch,
                                      'lengths': torch.full((len(batch),), size)})).tolist())
            effects = probabilities[i] - np.array(scores)
            words = tokenize(row['text'])[:size]
            order = np.argsort(np.abs(effects))[::-1][:12]
            example['method'] = 'probability change when one token is replaced with <unk>; not a causal explanation'
            example['contributions'] = [{'token_position': int(j), 'token': words[j],
                                          'positive_probability_change': float(effects[j])} for j in order if j < len(words)]
        examples.append(example)
    (run / 'error_examples.json').write_text(json.dumps(examples, indent=2, ensure_ascii=False) + '\n')
    buckets = []
    for lo, hi in [(0, 50), (50, 100), (100, 150), (150, 100000)]:
        mask = (lengths >= lo) & (lengths < hi)
        buckets.append({'minimum_tokens': lo, 'maximum_tokens_exclusive': hi,
                        'count': int(mask.sum()), 'accuracy': float(np.mean(prediction[mask] == labels[mask]))})
    (run / 'quality_by_length.json').write_text(json.dumps(buckets, indent=2) + '\n')
    print(json.dumps({'model': name, 'examples': len(examples), 'quality_by_length': buckets}), flush=True)


if __name__ == '__main__':
    main()

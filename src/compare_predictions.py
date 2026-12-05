import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', default='full')
    parser.add_argument('--data', default='data/processed/full')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = np.load(data / 'test_labels.npy')
    ids = np.load(data / 'test_ids.npy')
    identity = json.loads((data / 'metadata.json').read_text())['dataset_id']
    probabilities, correct, quality = {}, {}, {}
    for model in ('linear', 'mean_mlp', 'text_cnn'):
        run = Path('outputs') / f'{args.stage}_{model}_n1'
        result = json.loads((run / 'result.json').read_text())
        assert result['dataset_id'] == identity
        p = np.load(run / 'test_probabilities.npy')
        assert p.shape == labels.shape
        probabilities[model] = p
        correct[model] = (p >= 0.5) == labels
        assert abs(float(correct[model].mean()) - result['test']['accuracy']) < 1e-12
        quality[model] = result['test']
    pairs = []
    rng = np.random.default_rng(42)
    for a, b in itertools.combinations(probabilities, 2):
        masks = {'both_correct': correct[a] & correct[b],
                 'only_a_correct': correct[a] & ~correct[b],
                 'only_b_correct': ~correct[a] & correct[b],
                 'both_wrong': ~correct[a] & ~correct[b]}
        counts = {name: int(mask.sum()) for name, mask in masks.items()}
        assert sum(counts.values()) == len(labels)
        examples = []
        for name, mask in masks.items():
            for label in (0, 1):
                candidates = np.flatnonzero(mask & (labels == label))
                for i in rng.choice(candidates, min(2, len(candidates)), replace=False):
                    examples.append({'case': name, 'review_id': int(ids[i]), 'label': int(labels[i]),
                                     'positive_probabilities': {m: float(p[i]) for m, p in probabilities.items()}})
        pairs.append({'model_a': a, 'model_b': b, 'counts': counts,
                      'accuracy_b_minus_a_pp': 100 * (counts['only_b_correct'] - counts['only_a_correct']) / len(labels),
                      'examples': examples})
    result = {'stage': args.stage, 'dataset_id': identity, 'test_rows': len(labels),
              'quality': quality, 'pairs': pairs,
              'sampling': 'At most two examples per true class and agreement case; seed 42. Case samples are not representative of the full test set.'}
    (out / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'test_rows': len(labels), 'pairs': [{k: v for k, v in p.items() if k != 'examples'} for p in pairs]}), flush=True)


if __name__ == '__main__':
    main()

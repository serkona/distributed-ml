import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import pickletools
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
MODELS = ('linear', 'mean_mlp', 'text_cnn')
REPLICA_ABSOLUTE_TOLERANCE = 1e-5


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def replica_difference(first, second, parameters):
    with zipfile.ZipFile(first) as a, zipfile.ZipFile(second) as b:
        names_a = {name.split('/', 1)[1]: name for name in a.namelist()}
        names_b = {name.split('/', 1)[1]: name for name in b.namelist()}
        pkl = a.read(names_a['data.pkl'])
        assert pkl == b.read(names_b['data.pkl']), str(first)
        storages = {arg for op, arg, _ in pickletools.genops(pkl)
                    if op.name == 'GLOBAL' and 'Storage' in arg}
        assert storages == {'torch FloatStorage'}, storages
        byteorder = a.read(names_a['byteorder']).decode()
        assert byteorder == b.read(names_b['byteorder']).decode()
        data_names = sorted(name for name in names_a if name.startswith('data/'))
        assert data_names == sorted(name for name in names_b if name.startswith('data/'))
        count, unequal, maximum, sum_squared = 0, 0, 0.0, 0.0
        for name in data_names:
            values = []
            for archive, names in ((a, names_a), (b, names_b)):
                value = array('f')
                value.frombytes(archive.read(names[name]))
                if sys.byteorder != byteorder:
                    value.byteswap()
                values.append(value)
            assert len(values[0]) == len(values[1])
            count += len(values[0])
            for x, y in zip(*values):
                assert math.isfinite(x) and math.isfinite(y), str(first)
                difference = abs(x - y)
                if difference:
                    unequal += 1
                    maximum = max(maximum, difference)
                    sum_squared += difference * difference
        assert count == parameters, (count, parameters)
        return {'parameters': count, 'unequal_parameters': unequal,
                'max_absolute_difference': maximum,
                'root_mean_square_difference': math.sqrt(sum_squared / count),
                'bitwise_equal_parameters': unequal == 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--complete', action='store_true')
    args = parser.parse_args()
    checked = 0
    for manifest in OUT.glob('node*/*/download-checksums.json'):
        for name, expected in json.loads(manifest.read_text()).items():
            assert sha256(manifest.parent / name) == expected, str(manifest.parent / name)
            checked += 1
    results = {p.parent.name: json.loads(p.read_text()) for p in (OUT / 'node1').glob('*/result.json')
               if (p.parent / 'download-checksums.json').exists()}
    expected = set()
    comparisons = []
    for stage in ('pilot', 'full'):
        for model in MODELS:
            prefixes = [f'{stage}_{model}', f'raw_{stage}_{model}',
                        f'inference_{model}' if stage == 'pilot' else f'inference_full_{model}']
            if stage == 'pilot':
                prefixes.append(f'batch1024_pilot_{model}')
            for prefix in prefixes:
                names = [prefix + f'_n{n}' for n in (1, 2)]
                expected.update(names)
                if not all(n in results for n in names):
                    continue
                a, b = [results[n] for n in names]
                assert a['dataset_id'] == b['dataset_id'], prefix
                assert a['config'] == b['config'], prefix
                assert (a['world_size'], b['world_size']) == (1, 2), prefix
                assert a['global_batch'] == b['global_batch'] == b['local_batch'] * 2, prefix
                if a['mode'] == 'train':
                    assert a['train_examples'] == b['train_examples'], prefix
                    assert [x['steps'] for x in a['history']] == [x['steps'] for x in b['history']], prefix
                    for source in ('models.py', 'run.py'):
                        assert a['source_sha256'][source] == b['source_sha256'][source], (prefix, source)
                else:
                    assert a['checkpoint_sha256'] == b['checkpoint_sha256'], prefix
                    assert a['examples'] == b['examples'], prefix
                    assert len(a['timings']) == len(b['timings']) == 3, prefix
                for name in names:
                    r = results[name]
                    if r['mode'] == 'inference_raw':
                        assert r['max_difference_from_prepared_input'] < 1e-4, name
                    if r['world_size'] == 2:
                        assert (OUT / 'node2' / name / 'download-checksums.json').exists(), name
                comparisons.append(prefix)
    replicas = {}
    for name, result in results.items():
        if result['mode'] == 'train' and result['world_size'] == 2:
            replicas[name] = replica_difference(OUT / 'node1' / name / 'best.pt',
                                                OUT / 'node2' / name / 'best.pt',
                                                result['parameters'])
            assert replicas[name]['max_absolute_difference'] <= REPLICA_ABSOLUTE_TOLERANCE, (name, replicas[name])
    missing = sorted(expected - set(results))
    if args.complete and missing:
        raise RuntimeError('Incomplete experiment suite: ' + ', '.join(missing))
    report = {'verified_files': checked, 'verified_comparison_pairs': comparisons,
              'exported_runs': len(results), 'expected_runs': len(expected), 'missing_runs': missing,
              'complete': not missing, 'training_replica_differences': replicas,
              'training_replica_absolute_tolerance': REPLICA_ABSOLUTE_TOLERANCE}
    (OUT / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ('verified_comparison_pairs', 'missing_runs', 'training_replica_differences')}))


if __name__ == '__main__':
    main()

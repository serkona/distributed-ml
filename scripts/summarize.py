import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
launcher_path = ROOT / 'outputs/launcher-timings.json'
launcher = json.loads(launcher_path.read_text())['runs'] if launcher_path.exists() else {}
rows = []
for path in sorted((ROOT / 'outputs/node1').glob('*/result.json')):
    if not (path.parent / 'download-checksums.json').exists():
        continue
    r = json.loads(path.read_text())
    other = ROOT / 'outputs/node2' / path.parent.name / 'result-rank1.json'
    resources = [r['resources']]
    if r['world_size'] == 2 and other.exists():
        resources.append(json.loads(other.read_text())['resources'])
    seconds = r['train_seconds'] if r['mode'] == 'train' else r['median_seconds']
    row = {'run': path.parent.name, 'comparison': path.parent.name.rsplit('_n', 1)[0],
           'stage': r['config']['stage'], 'model': r['model'], 'mode': r['mode'], 'nodes': r['world_size'],
           'accuracy': r['test']['accuracy'], 'f1': r['test']['f1'], 'seconds': seconds,
           'validation_best_f1': r.get('validation_best_f1'),
           'best_epoch': r.get('best_epoch'),
           'train_seconds_to_best_epoch': (sum(h['train_seconds'] for h in r['history'] if h['epoch'] <= r['best_epoch'])
                                           if r['mode'] == 'train' else None),
           'train_rows': r['history'][0]['examples'] if r['mode'] == 'train' else r['config']['train_size'],
           'examples_per_second': (r['train_examples'] if r['mode'] == 'train' else r['examples']) / seconds,
           'peak_ram_gib_max_node': max(x['peak_rss_bytes'] for x in resources) / 1024**3,
           'total_cpu_seconds': sum(x['cpu_seconds'] for x in resources),
           'host_sent_mib_all_nodes': sum(x['host_network_sent_bytes'] for x in resources) / 1024**2,
           'process_seconds': r['process_seconds'], 'global_batch': r['global_batch'],
           'max_node_wall_seconds': max((t['seconds'] for t in launcher.get(path.parent.name, [])), default=None),
           'used_nodes_cost_rub': seconds * r['world_size'] * 22.73352 / 3600,
           'speedup_vs_one_node': None, 'scaling_efficiency': None, 'process_speedup_vs_one_node': None,
           'max_node_wall_speedup_vs_one_node': None}
    rows.append(row)
for row in rows:
    baseline = next((r for r in rows if r['comparison'] == row['comparison'] and r['nodes'] == 1), None)
    if baseline:
        row['speedup_vs_one_node'] = baseline['seconds'] / row['seconds']
        row['scaling_efficiency'] = row['speedup_vs_one_node'] / row['nodes']
        row['process_speedup_vs_one_node'] = baseline['process_seconds'] / row['process_seconds']
        if baseline['max_node_wall_seconds'] and row['max_node_wall_seconds']:
            row['max_node_wall_speedup_vs_one_node'] = baseline['max_node_wall_seconds'] / row['max_node_wall_seconds']
out = ROOT / 'outputs/summary'
out.mkdir(parents=True, exist_ok=True)
(out / 'results.json').write_text(json.dumps(rows, indent=2) + '\n')
if rows:
    with (out / 'results.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
for row in rows:
    print(json.dumps(row))

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--input', required=True)
parser.add_argument('--out', required=True)
parser.add_argument('--stage', default='pilot')
parser.add_argument('--batch', type=int, default=256)
parser.add_argument('--runs-root', default='outputs')
args = parser.parse_args()
rows = json.loads(Path(args.input).read_text())
rows = [r for r in rows if r['stage'] == args.stage and r['global_batch'] == args.batch]
train_rows = next(r['train_rows'] for r in rows if r['mode'] == 'train')
figure_title = f'Train: {train_rows:,} reviews; global batch: {args.batch}'
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
models = ['linear', 'mean_mlp', 'text_cnn']
names = ['TF-IDF + logistic', 'Mean embeddings + MLP', 'TextCNN']
colors = {1: '#4C78A8', 2: '#F58518'}
for mode, value, ylabel, filename in [
    ('train', 'seconds', 'Training time, seconds (3 epochs)', 'training_time.png'),
    ('train', 'accuracy', 'Test accuracy', 'accuracy.png'),
    ('inference', 'examples_per_second', 'Reviews per second (prepared input)', 'inference_throughput.png'),
    ('inference_raw', 'examples_per_second', 'Reviews per second (raw text)', 'raw_inference_throughput.png')]:
    if not all(any(r['model'] == m and r['mode'] == mode and r['nodes'] == n for r in rows)
               for m in models for n in (1, 2)):
        continue
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for nodes in (1, 2):
        values = [next(r[value] for r in rows if r['model'] == m and r['mode'] == mode and r['nodes'] == nodes) for m in models]
        bars = ax.bar(np.arange(3) + (nodes - 1.5) * 0.35, values, width=0.35,
                      label=f'{nodes} VM' + ('s' if nodes == 2 else ''), color=colors[nodes])
        ax.bar_label(bars, labels=[f'{x:.3f}' if value == 'accuracy' else f'{x:,.1f}' for x in values], fontsize=8, padding=3)
    ax.set_xticks(np.arange(3), names)
    ax.set_ylabel(ylabel)
    ax.set_title(figure_title, fontsize=11, pad=12)
    ax.legend(frameon=False, loc='upper left' if mode == 'train' and value == 'seconds' else 'best')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=0.2)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1.05 if value == 'accuracy' else ax.get_ylim()[1] * 1.15)
    fig.tight_layout()
    fig.savefig(out / filename, dpi=180)
    plt.close(fig)

fig, ax = plt.subplots(figsize=(8.5, 4.5))
for model, label in zip(models, names):
    row = next(r for r in rows if r['model'] == model and r['mode'] == 'train' and r['nodes'] == 1)
    result = json.loads((Path(args.runs_root) / row['run'] / 'result.json').read_text())
    ax.plot([h['epoch'] for h in result['history']], [h['validation']['f1'] for h in result['history']],
            marker='o', label=label)
ax.set_xlabel('Epoch')
ax.set_ylabel('Validation F1')
ax.set_title(figure_title + '; 1 VM', fontsize=11, pad=12)
ax.set_xticks([1, 2, 3])
ax.legend(frameon=False)
ax.spines[['top', 'right']].set_visible(False)
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(out / 'validation_f1.png', dpi=180)
plt.close(fig)

raw_rows = [r for r in rows if r['mode'] == 'inference_raw' and r['nodes'] == 1]
if len(raw_rows) == len(models):
    components = []
    for model in models:
        row = next(r for r in raw_rows if r['model'] == model)
        result = json.loads((Path(args.runs_root) / row['run'] / 'result.json').read_text())
        timing = sorted(result['timings'], key=lambda t: t['seconds'])[1]
        parts = timing['local_components']
        values = [parts[k] for k in ('tokenize_seconds', 'feature_seconds', 'model_seconds')]
        values.append(max(0, timing['seconds'] - sum(values)))
        components.append(values)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    bottom = np.zeros(len(models))
    for index, label in enumerate(('Tokenization', 'Features', 'Model', 'Reading / other')):
        values = np.array(components)[:, index]
        ax.bar(names, values, bottom=bottom, label=label)
        bottom += values
    ax.set_ylabel('Seconds for 400,000 reviews, one VM')
    ax.set_title(figure_title, fontsize=11, pad=12)
    ax.legend(frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / 'raw_inference_components.png', dpi=180)
    plt.close(fig)

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import threading
import time

import numpy as np
import psutil
from scipy import sparse
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, roc_auc_score
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from models import make_model


class Data:
    def __init__(self, directory, part, model):
        self.labels = np.load(directory / (part + '_labels.npy'))
        self.ids = np.load(directory / (part + '_ids.npy'))
        self.model = model
        if model == 'linear':
            self.matrix = sparse.load_npz(directory / (part + '_linear.npz')).tocsr()
        else:
            self.tokens = np.load(directory / (part + '_tokens.npy'), mmap_mode='r')
            self.lengths = np.load(directory / (part + '_lengths.npy'))

    def batch(self, ids):
        if self.model == 'linear':
            matrix = self.matrix[ids]
            return {'indices': torch.from_numpy(matrix.indices.astype(np.int64)),
                    'offsets': torch.from_numpy(matrix.indptr[:-1].astype(np.int64)),
                    'values': torch.from_numpy(matrix.data)}
        width = max(5, int(self.lengths[ids].max()))
        return {'tokens': torch.from_numpy(self.tokens[ids, :width].astype(np.int64)),
                'lengths': torch.from_numpy(self.lengths[ids].astype(np.int64))}


def metrics(labels, probabilities):
    predictions = probabilities >= 0.5
    return {'accuracy': float(accuracy_score(labels, predictions)),
            'f1': float(f1_score(labels, predictions, zero_division=0)),
            'macro_f1': float(f1_score(labels, predictions, average='macro', zero_division=0)),
            'log_loss': float(log_loss(labels, np.clip(probabilities.astype(np.float64), 1e-7, 1 - 1e-7))),
            'roc_auc': float(roc_auc_score(labels, probabilities)),
            'confusion_matrix': confusion_matrix(labels, predictions, labels=[0, 1]).tolist()}


class Monitor:
    def __init__(self, path):
        self.path = path
        self.done = threading.Event()
        self.process = psutil.Process()
        self.start_cpu = self.process.cpu_times()
        self.start_net = psutil.net_io_counters()
        self.peak_rss = 0
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()

    def sample(self):
        self.process.cpu_percent()
        with self.path.open('w') as output:
            while not self.done.wait(1):
                rss = self.process.memory_info().rss
                self.peak_rss = max(self.peak_rss, rss)
                output.write(json.dumps({'utc': datetime.now(timezone.utc).isoformat(), 'rss_bytes': rss,
                                         'process_cpu_percent': self.process.cpu_percent()}) + '\n')
                output.flush()

    def finish(self):
        self.done.set()
        self.thread.join()
        cpu, net = self.process.cpu_times(), psutil.net_io_counters()
        return {'peak_rss_bytes': max(self.peak_rss, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
                'cpu_seconds': cpu.user + cpu.system - self.start_cpu.user - self.start_cpu.system,
                'host_network_sent_bytes': net.bytes_sent - self.start_net.bytes_sent,
                'host_network_received_bytes': net.bytes_recv - self.start_net.bytes_recv}


def barrier(world):
    if world > 1:
        dist.barrier()


def worst(seconds, world):
    value = torch.tensor(seconds, dtype=torch.float64)
    if world > 1:
        dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return value.item()


@torch.inference_mode()
def predict(model, data, local_batch, rank, world):
    model.eval()
    all_probabilities = torch.zeros(len(data.labels), dtype=torch.float32)
    indexes = np.arange(rank, len(data.labels), world)
    barrier(world)
    start = time.perf_counter()
    for i in range(0, len(indexes), local_batch):
        ids = indexes[i:i + local_batch]
        all_probabilities[ids] = torch.sigmoid(model(data.batch(ids)))
    compute = time.perf_counter() - start
    if world > 1:
        dist.all_reduce(all_probabilities, op=dist.ReduceOp.SUM)
    elapsed = worst(time.perf_counter() - start, world)
    return all_probabilities.numpy(), {'seconds': elapsed, 'local_compute_seconds': compute,
                                       'examples_per_second': len(data.labels) / elapsed}


def checkpoint(path, model, args, config, metadata, epoch, optimizer=None):
    payload = {'model': model.state_dict(), 'model_name': args.model,
               'settings': config['models'][args.model], 'metadata': metadata,
               'config': config, 'epoch': epoch}
    if optimizer is not None:
        payload['optimizer'] = optimizer.state_dict()
    temp = path.with_suffix('.tmp')
    torch.save(payload, temp)
    temp.replace(path)


def main():
    process_start = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['linear', 'mean_mlp', 'text_cnn'], required=True)
    parser.add_argument('--mode', choices=['train', 'inference'], default='train')
    parser.add_argument('--config', default='configs/pilot.json')
    parser.add_argument('--data', default='data/processed/pilot')
    parser.add_argument('--out', required=True)
    parser.add_argument('--checkpoint')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--limit-train', type=int)
    parser.add_argument('--limit-eval', type=int)
    parser.add_argument('--batch', type=int)
    parser.add_argument('--threads', type=int)
    parser.add_argument('--skip-test', action='store_true')
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    for key, value in [('epochs', args.epochs), ('global_batch', args.batch), ('threads_per_node', args.threads)]:
        if value is not None:
            config[key] = value
    torch.set_num_threads(config['threads_per_node'])
    torch.set_num_interop_threads(1)
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    rank, world = int(os.getenv('RANK', 0)), int(os.getenv('WORLD_SIZE', 1))
    if config['global_batch'] % world:
        raise ValueError('Global batch must be divisible by world size')
    local_batch = config['global_batch'] // world
    if world > 1:
        dist.init_process_group('gloo', timeout=timedelta(minutes=5))
    out, directory = Path(args.out), Path(args.data)
    out.mkdir(parents=True, exist_ok=True)
    monitor = Monitor(out / f'resources-rank{rank}.jsonl')
    metadata = json.loads((directory / 'metadata.json').read_text())
    model = make_model(args.model, metadata, config['models'][args.model])
    result = {'model': args.model, 'mode': args.mode, 'world_size': world, 'rank': rank,
              'global_batch': config['global_batch'], 'local_batch': local_batch,
              'threads_per_node': config['threads_per_node'], 'config': config,
              'dataset_id': metadata['dataset_id'], 'torch_version': str(torch.__version__),
              'python_version': platform.python_version(), 'hostname': platform.node(),
              'parameters': sum(p.numel() for p in model.parameters()),
              'started_at_utc': datetime.now(timezone.utc).isoformat(),
              'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('src').glob('*.py')}}
    if args.mode == 'train':
        train = Data(directory, 'train', args.model)
        validation = Data(directory, 'validation', args.model)
        if args.limit_eval:
            validation.labels = validation.labels[:args.limit_eval]
        train_count = min(len(train.labels), args.limit_train or len(train.labels))
        if train_count % world:
            raise ValueError('Sample count must be divisible by world size for equal loss weighting')
        wrapped = DDP(model, device_ids=None) if world > 1 else model
        optimizer = torch.optim.Adam(wrapped.parameters(), lr=config['models'][args.model]['learning_rate'])
        objective = torch.nn.BCEWithLogitsLoss()
        result['startup_seconds'] = time.perf_counter() - process_start
        history, best = [], -1
        train_start = time.perf_counter()
        for epoch in range(config['epochs']):
            wrapped.train()
            permutation = np.random.default_rng(config['seed'] + epoch).permutation(train_count)
            loss_sum, examples, steps = 0.0, 0, 0
            barrier(world)
            epoch_start = time.perf_counter()
            for offset in range(0, train_count, config['global_batch']):
                whole_batch = permutation[offset:offset + config['global_batch']]
                ids = whole_batch[rank::world]
                optimizer.zero_grad(set_to_none=True)
                logits = wrapped(train.batch(ids))
                labels = torch.from_numpy(train.labels[ids].astype(np.float32))
                loss = objective(logits, labels)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(ids)
                examples += len(ids)
                steps += 1
                if steps % 250 == 0 and rank == 0:
                    checkpoint(out / 'progress.pt', model, args, config, metadata, epoch, optimizer)
                    print(json.dumps({'epoch': epoch + 1, 'step': steps, 'local_loss': loss_sum / examples}), flush=True)
                if args.max_steps and steps >= args.max_steps:
                    break
            barrier(world)
            seconds = worst(time.perf_counter() - epoch_start, world)
            totals = torch.tensor([loss_sum, examples], dtype=torch.float64)
            if world > 1:
                dist.all_reduce(totals)
            probabilities, validation_timing = predict(model, validation, local_batch, rank, world)
            quality = metrics(validation.labels, probabilities)
            record = {'epoch': epoch + 1, 'train_seconds': seconds,
                      'examples': int(totals[1].item()), 'steps': steps,
                      'examples_per_second': totals[1].item() / seconds,
                      'train_loss': (totals[0] / totals[1]).item(),
                      'validation': quality, 'validation_timing': validation_timing}
            history.append(record)
            if quality['f1'] > best:
                best = quality['f1']
                checkpoint(out / 'best.pt', model, args, config, metadata, epoch + 1)
                np.save(out / f'validation_probabilities-rank{rank}.npy', probabilities)
                result['best_epoch'] = epoch + 1
            if rank == 0:
                checkpoint(out / 'last.pt', model, args, config, metadata, epoch + 1, optimizer)
                (out / 'history.json').write_text(json.dumps(history, indent=2))
                print(json.dumps(record), flush=True)
        result['history'] = history
        result['train_seconds'] = sum(h['train_seconds'] for h in history)
        result['train_with_validation_seconds'] = time.perf_counter() - train_start
        result['train_examples'] = sum(h['examples'] for h in history)
        result['validation_best_f1'] = best
        if not args.skip_test:
            model.load_state_dict(torch.load(out / 'best.pt', weights_only=True)['model'])
            test = Data(directory, 'test', args.model)
            if args.limit_eval:
                test.labels = test.labels[:args.limit_eval]
            probabilities, timing = predict(model, test, local_batch, rank, world)
            result['test'] = metrics(test.labels, probabilities)
            result['test_timing'] = timing
            if rank == 0:
                np.save(out / 'test_probabilities.npy', probabilities)
    else:
        if not args.checkpoint:
            raise ValueError('--checkpoint is required for inference')
        saved = torch.load(args.checkpoint, weights_only=True)
        if saved['metadata']['dataset_id'] != metadata['dataset_id'] or saved['model_name'] != args.model:
            raise ValueError('Checkpoint/dataset mismatch')
        model.load_state_dict(saved['model'])
        result['checkpoint_sha256'] = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
        test = Data(directory, 'test', args.model)
        if args.limit_eval:
            test.labels = test.labels[:args.limit_eval]
        model.eval()
        with torch.inference_mode():
            for _ in range(3):
                model(test.batch(np.arange(min(local_batch, len(test.labels)))))
        result['startup_seconds'] = time.perf_counter() - process_start
        timings = []
        for repeat in range(args.repeats):
            probabilities, timing = predict(model, test, local_batch, rank, world)
            timings.append(timing)
            if rank == 0:
                print(json.dumps({'repeat': repeat + 1, **timing}), flush=True)
        result['timings'] = timings
        result['median_seconds'] = float(np.median([t['seconds'] for t in timings]))
        result['test'] = metrics(test.labels, probabilities)
        result['examples'] = len(test.labels)
        if rank == 0:
            write_start = time.perf_counter()
            np.save(out / 'test_probabilities.npy', probabilities)
            result['output_write_seconds'] = time.perf_counter() - write_start
    barrier(world)
    result['process_seconds'] = time.perf_counter() - process_start
    result['resources'] = monitor.finish()
    (out / f'result-rank{rank}.json').write_text(json.dumps(result, indent=2) + '\n')
    if rank == 0:
        (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({'completed': True, 'model': args.model, 'mode': args.mode,
                          'world_size': world, 'process_seconds': result['process_seconds']}), flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()

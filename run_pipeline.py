"""Run the whole v2 baseline: rebuild the dataset, train 160 epochs, test, infer and project.

Every run directory keeps its own copy of the code, inputs and outputs. --resume
continues from that copy and the last finished epoch.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path
from experiment_utils import atomic_json, sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run_dir', required=True)
    parser.add_argument('--rgram_dir', default='rgram')
    parser.add_argument('--split_json', default='outputs/splits/split.json')
    parser.add_argument('--epochs', type=int, default=160)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--full_val_every', type=int, default=10)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    run = Path(args.run_dir).resolve()
    run.mkdir(parents=True, exist_ok=True)
    config_path = run / 'pipeline_config.json'
    state_path = run / 'pipeline_status.json'
    if config_path.exists() and not args.resume:
        raise FileExistsError('Run already exists; choose another path or --resume')
    lock = run / 'pipeline.lock'
    if lock.exists():
        pid = int(lock.read_text())
        try:
            os.kill(pid, 0)
        except OSError:
            lock.unlink()
        else:
            raise RuntimeError(f'Pipeline already running, PID={pid}')
    fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    completed = []
    stage = 'preflight'
    try:
        if args.resume:
            cfg = json.loads(config_path.read_text(encoding='utf-8'))
            old = json.loads(state_path.read_text(encoding='utf-8'))
            completed = old.get('completed_stages', [])
        else:
            import torch
            from data_process import find_rgram_lbl_files, get_track_id_from_path

            if not torch.cuda.is_available():
                raise RuntimeError('CUDA is required for this full run')
            raw = Path(args.rgram_dir).resolve()
            split_path = Path(args.split_json).resolve()
            split = json.loads(split_path.read_text(encoding='utf-8'))
            sets = [set(v) for v in split['files'].values()]
            if len(sets) != 3 or any(sets[i] & sets[j] for i in range(3) for j in range(i)):
                raise ValueError('Split files must be disjoint train/val/test sets')
            expected = set.union(*sets)
            labels = find_rgram_lbl_files(raw)
            actual = {get_track_id_from_path(p) + '_dataset.npz' for p in labels}
            if actual != expected or len(actual) != len(labels):
                raise ValueError('Raw labels and frozen split do not match exactly')
            if shutil.disk_usage(run).free < 100 * 1024**3:
                raise RuntimeError('Need at least 100 GiB free for this run')
            source = run / 'source'
            source.mkdir()
            for p in root.glob('*.py'):
                shutil.copy2(p, source / p.name)
            shutil.copytree(root / 'tests', source / 'tests')
            for name in ('README.md', 'environment.yml'):
                if (root / name).exists():
                    shutil.copy2(root / name, source / name)
            atomic_json(
                run / 'source_hashes.json',
                {str(p.relative_to(source)): sha256_file(p) for p in source.rglob('*') if p.is_file()},
            )
            baseline = run / 'historical_baseline'
            baseline.mkdir()
            for name, path in {
                'split.json': split_path,
                'normalization.json': root / 'outputs/stats/summary.json',
                'train_args.json': root / 'outputs/logs/train_args.json',
                'train_log.csv': root / 'outputs/logs/train_log.csv',
                'best_unet.pth': root / 'outputs/checkpoints/best_unet.pth',
            }.items():
                if path.exists():
                    shutil.copy2(path, baseline / name)
            split.setdefault('meta', {})['data_dir'] = str(run / 'dataset')
            atomic_json(run / 'split.json', split)
            cfg = dict(
                run_dir=str(run),
                rgram_dir=str(raw),
                epochs=args.epochs,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                full_val_every=args.full_val_every,
                expected_files=len(expected),
                train_epoch_size=10000,
                val_epoch_size=max(1900, len(split['files']['val'])),
                device=torch.cuda.get_device_name(0),
                python=sys.executable,
                torch=torch.__version__,
                created_at=datetime.now().isoformat(),
                normalization='train_only_clipped_log1p_baseline',
                scheduler='cosine',
                code_root=str(source),
            )
            atomic_json(config_path, cfg)
        source = Path(cfg['code_root'])
        env = dict(os.environ, PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg')
        # check the code copy before resuming
        hashes = json.loads((run / 'source_hashes.json').read_text(encoding='utf-8'))
        if any(sha256_file(source / name) != digest for name, digest in hashes.items()):
            raise ValueError('Source snapshot changed')

        def status(state, **extra):
            atomic_json(
                state_path,
                dict(
                    state=state,
                    stage=stage,
                    pid=os.getpid(),
                    completed_stages=completed,
                    updated_at=datetime.now().isoformat(),
                    **extra,
                ),
            )

        def execute(name, script, *params):
            nonlocal stage
            stage = name
            if name in completed:
                return
            status('running')
            cmd = [sys.executable, '-u', '-B', str(source / script), *map(str, params)]
            print('START', name, ' '.join(cmd), flush=True)
            atomic_json(run / f'command_{name}.json', cmd)
            subprocess.run(cmd, cwd=root, env=env, check=True)
            completed.append(name)
            status('running')
            print('DONE', name, flush=True)

        execute('rebuild', 'data_process.py', '--lbl_dir', cfg['rgram_dir'], '--out_dir', run / 'dataset')
        manifest = json.loads((run / 'dataset/dataset_manifest.json').read_text(encoding='utf-8'))
        if manifest['status'] != 'complete' or manifest['num_files'] != cfg['expected_files']:
            raise RuntimeError('Dataset rebuild incomplete')
        execute(
            'statistics',
            'check_npz_stats.py',
            '--data_dir',
            run / 'dataset',
            '--out_dir',
            run / 'stats',
            '--split_json',
            run / 'split.json',
            '--noise_scaling_factor',
            5,
        )
        summary = json.loads((run / 'stats/summary.json').read_text(encoding='utf-8'))
        if summary['num_ok'] != cfg['expected_files'] or summary['normalization_fit']['split'] != 'train':
            raise RuntimeError('Quality check or train-only normalization failed')
        train = [
            '--data_dir',
            run / 'dataset',
            '--split_json',
            run / 'split.json',
            '--summary_json',
            run / 'stats/summary.json',
            '--out_dir',
            run,
            '--epochs',
            cfg['epochs'],
            '--batch_size',
            cfg['batch_size'],
            '--num_workers',
            cfg['num_workers'],
            '--train_epoch_size',
            cfg['train_epoch_size'],
            '--val_epoch_size',
            cfg['val_epoch_size'],
            '--full_val_every',
            cfg['full_val_every'],
            '--device',
            'cuda',
            '--scheduler',
            'cosine',
        ]
        last = run / 'checkpoints/last_unet.pth'
        if args.resume and last.exists():
            train += ['--resume', last]
        execute('training', 'train_unet.py', *train)
        best = run / 'checkpoints/best_full_unet.pth'
        if not best.exists():
            best = run / 'checkpoints/best_unet.pth'
        execute(
            'test_evaluation',
            'evaluate_unet.py',
            '--checkpoint',
            best,
            '--split',
            'test',
            '--out_dir',
            run / 'test_evaluation',
        )
        execute(
            'inference',
            'infer_full_image.py',
            '--data_dir',
            run / 'dataset',
            '--split_json',
            run / 'split.json',
            '--checkpoint',
            best,
            '--out_dir',
            run / 'inference/test',
            '--split',
            'test',
            '--batch_size',
            cfg['batch_size'],
        )
        execute(
            'projection',
            'project_denoised_to_rgram.py',
            '--inference_dir',
            run / 'inference/test/npz',
            '--rgram_dir',
            cfg['rgram_dir'],
            '--source_data_dir',
            run / 'dataset',
            '--out_dir',
            run / 'projection/test',
        )
        stage = 'complete'
        status('complete', selected_checkpoint=str(best))
        print('PIPELINE COMPLETE', run, flush=True)
    except BaseException as exc:
        atomic_json(
            state_path,
            dict(
                state='failed',
                stage=stage,
                pid=os.getpid(),
                completed_stages=completed,
                error=repr(exc),
                traceback=traceback.format_exc(),
                updated_at=datetime.now().isoformat(),
            ),
        )
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()

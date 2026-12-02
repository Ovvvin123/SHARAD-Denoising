"""Small end-to-end smoke: raw labels -> v2 samples -> train-only stats -> train/evaluate/infer/project."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
root = ROOT / 'outputs' / f'smoke_v2_{int(time.time())}'
raw = root / 'rgram'
raw.mkdir(parents=True)
rng = np.random.default_rng(123)
files = []
for i in range(3):
    tid = f'S_{i+1:06d}01'
    name = tid + '_RGRAM'
    image = rng.uniform(0, 1e-4, (80, 40)).astype('<f4')
    image[40, :] = 0.01
    image[47, :] += 0.0003
    image.tofile(raw / (name + '.IMG'))
    (raw / (name + '.LBL')).write_text(
        f'^IMAGE = "{name}.IMG"\nLINES = 80\nLINE_SAMPLES = 40\nSAMPLE_TYPE = PC_REAL\nSAMPLE_BITS = 32\n'
    )
    files.append(tid + '_dataset.npz')
(root / 'split.json').write_text(
    json.dumps({'files': dict(zip(['train', 'val', 'test'], [[n] for n in files]))})
)
env = dict(os.environ, PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg')


def run(*args):
    print('RUN', ' '.join(map(str, args)), flush=True)
    subprocess.run([sys.executable, '-u', '-B', *map(str, args)], cwd=ROOT, env=env, check=True)


run('data_process.py', '--lbl_dir', raw, '--out_dir', root / 'data', '--reflection_depth', 12)
run(
    'check_npz_stats.py',
    '--data_dir',
    root / 'data',
    '--out_dir',
    root / 'stats',
    '--split_json',
    root / 'split.json',
)
run(
    'train_unet.py',
    '--data_dir',
    root / 'data',
    '--split_json',
    root / 'split.json',
    '--summary_json',
    root / 'stats/summary.json',
    '--out_dir',
    root / 'run',
    '--epochs',
    2,
    '--train_epoch_size',
    4,
    '--val_epoch_size',
    2,
    '--batch_size',
    2,
    '--patch_h',
    8,
    '--patch_w',
    16,
    '--base_channels',
    4,
    '--depth',
    1,
    '--device',
    'cuda',
    '--full_val_every',
    1,
    '--preview_every',
    1,
    '--save_every',
    1,
    '--scheduler',
    'cosine',
)
checkpoint = root / 'run/checkpoints/best_full_unet.pth'
run('evaluate_unet.py', '--checkpoint', checkpoint, '--out_dir', root / 'test', '--split', 'test')
run(
    'infer_full_image.py',
    '--data_dir',
    root / 'data',
    '--split_json',
    root / 'split.json',
    '--checkpoint',
    checkpoint,
    '--out_dir',
    root / 'inference',
    '--overlap',
    4,
)
run(
    'project_denoised_to_rgram.py',
    '--inference_dir',
    root / 'inference/npz',
    '--source_data_dir',
    root / 'data',
    '--rgram_dir',
    raw,
    '--out_dir',
    root / 'projected',
)
# the second run has to reuse the existing outputs
run(
    'infer_full_image.py',
    '--data_dir',
    root / 'data',
    '--split_json',
    root / 'split.json',
    '--checkpoint',
    checkpoint,
    '--out_dir',
    root / 'inference',
    '--overlap',
    4,
)
print('SMOKE_PASS', root, flush=True)

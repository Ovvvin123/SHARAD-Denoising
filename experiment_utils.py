"""Small shared helpers for immutable experiment inputs and atomic outputs."""
import hashlib
import json
import os
from pathlib import Path


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(temp,path)


def training_contract(args):
    root=Path(args.data_dir)
    manifest=root/'dataset_manifest.json'
    summary=json.loads(Path(args.summary_json).read_text(encoding='utf-8'))
    return dict(split_sha256=sha256_file(args.split_json),summary_sha256=sha256_file(args.summary_json),
                data_manifest_sha256=sha256_file(manifest) if manifest.exists() else None,
                normalization=summary['recommended_log1p_norm'],
                data_dir=str(root.resolve()),
                settings={k:getattr(args,k) for k in ('patch_h','patch_w','alpha_min','alpha_max',
                'noise_scaling_factor','in_channels','out_channels','base_channels','depth','norm',
                'up_mode','dropout','batch_size','num_workers','train_epoch_size','val_epoch_size','seed','amp')},
                evaluation_protocol='masked-global-sums-v2-uniform-crops')

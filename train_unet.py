"""Residual U-Net baseline with versioned inputs, exact metric aggregation and safe resume."""
from __future__ import annotations
import argparse
import csv
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.optim import AdamW
from dataset import build_dataloader
from model_unet import ResidualUNet,count_parameters
from metrics import masked_smooth_l1_loss,compute_batch_metrics,update_running_sums,finalize_running_sums
from experiment_utils import atomic_json,training_contract


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_dir',default='radar_ai_dataset')
    p.add_argument('--split_json',default='outputs/splits/split.json')
    p.add_argument('--summary_json',default='outputs/stats/summary.json')
    p.add_argument('--out_dir',default='')
    for name in ('checkpoint_dir','preview_dir','log_dir'):
        p.add_argument('--'+name,default='')
    for name,default in [('patch_h',176),('patch_w',256),('train_epoch_size',10000),('val_epoch_size',1900),
                         ('batch_size',8),('num_workers',0),('base_channels',32),('depth',3),
                         ('in_channels',1),('out_channels',1),('epochs',160),('preview_every',10),
                         ('save_every',20),('full_val_every',10),('seed',2026),('cache_mb',256)]:
        p.add_argument('--'+name,type=int,default=default)
    for name,default in [('alpha_min',.5),('alpha_max',1.5),('noise_scaling_factor',5.),
                         ('dropout',0.),('lr',1e-4),('min_lr',1e-6),('weight_decay',1e-4),('grad_clip',1.)]:
        p.add_argument('--'+name,type=float,default=default)
    p.add_argument('--norm',default='group',choices=['group','batch','instance','none'])
    p.add_argument('--up_mode',default='bilinear',choices=['bilinear','transpose'])
    p.add_argument('--scheduler',default='none',choices=['none','cosine'])
    p.add_argument('--amp',action='store_true',default=True)
    p.add_argument('--no_amp',action='store_false',dest='amp')
    p.add_argument('--resume',default='')
    p.add_argument('--device',default='auto',choices=['auto','cuda','cpu'])
    a=p.parse_args()
    if min(a.epochs,a.batch_size,a.train_epoch_size,a.val_epoch_size,a.patch_h,a.patch_w)<1:
        p.error('Epochs, sample counts and dimensions must be positive')
    if a.in_channels!=1 or a.out_channels!=1:
        p.error('This dataset and residual objective require one input/output channel')
    return a


def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)


def make_model(args):
    return ResidualUNet(**{k:getattr(args,k) for k in ('in_channels','out_channels','base_channels',
                          'depth','norm','up_mode','dropout')})


def capture_rng():
    nr=np.random.get_state()
    return dict(python=random.getstate(),numpy=[nr[0],nr[1].tolist(),nr[2],nr[3],nr[4]],
                torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python']);nr=state['numpy']
    np.random.set_state((nr[0],np.asarray(nr[1],dtype=np.uint32),nr[2],nr[3],nr[4]))
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def save_checkpoint(path,model,optimizer,scaler,epoch,best_val_loss,args,scheduler=None,
                    contract=None,best_full_loss=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    ckpt=dict(epoch=epoch,best_val_loss=best_val_loss,model_state=model.state_dict(),
              optimizer_state=optimizer.state_dict(),scaler_state=scaler.state_dict(),args=vars(args),
              rng_state=capture_rng(),contract=contract,best_full_loss=best_full_loss,
              normalization=contract['normalization'] if contract else None,
              scheduler_state=scheduler.state_dict() if scheduler else None,schema_version=2)
    temp=path.with_suffix(path.suffix+'.tmp');torch.save(ckpt,temp);os.replace(temp,path)


def load_checkpoint(path,model,optimizer,scaler,device,scheduler=None,contract=None):
    ckpt=torch.load(path,map_location=device,weights_only=True)
    if contract is not None and ckpt.get('contract')!=contract:
        raise ValueError('Resume inputs/configuration differ from checkpoint; start a new run instead')
    model.load_state_dict(ckpt['model_state']);optimizer.load_state_dict(ckpt['optimizer_state'])
    scaler.load_state_dict(ckpt.get('scaler_state',{}))
    if scheduler is not None:
        if ckpt.get('scheduler_state') is None:
            raise ValueError('Missing scheduler state')
        scheduler.load_state_dict(ckpt['scheduler_state'])
    if 'rng_state' in ckpt:restore_rng(ckpt['rng_state'])
    return ckpt


def to_uint8_image(img,clip01=False):
    img=np.asarray(img,np.float32)
    if clip01:return np.round(np.clip(img,0,1)*255).astype(np.uint8)
    hi=max(float(np.nanmax(np.abs(img))),1e-12)
    return np.round(np.clip(.5+img/(2*hi),0,1)*255).astype(np.uint8)


@torch.no_grad()
def save_preview(model,val_loader,device,epoch,preview_dir,max_items=4):
    model.eval();batch=next(iter(val_loader));x=batch['noisy'].to(device)
    den=x-model(x);preview_dir=Path(preview_dir);preview_dir.mkdir(parents=True,exist_ok=True)
    for i in range(min(max_items,len(x))):
        valid=batch['mask'][i,0].numpy()>0
        arrays=[x[i,0].cpu().numpy(),batch['reflection'][i,0].numpy(),den[i,0].cpu().numpy(),
                (x-den)[i,0].cpu().numpy()]
        panels=[to_uint8_image(np.where(valid,v,0),clip01=j<3) for j,v in enumerate(arrays)]
        Image.fromarray(np.concatenate(panels,axis=0)).save(preview_dir/f'epoch_{epoch:03d}_{i}.png')


def run_epoch(model,loader,device,args,epoch=0,optimizer=None,scaler=None):
    training=optimizer is not None;model.train(training);running={};start=time.monotonic()
    with torch.set_grad_enabled(training):
        for step,batch in enumerate(loader,1):
            x,t,m=(batch[k].to(device,non_blocking=True) for k in ('noisy','reflection','mask'))
            if not (m > 0).any():
                # No supervised pixels: do not update optimizer/weight decay.
                # Keep validation crop locations unchanged for reproducibility.
                print(f'Skipping empty batch: epoch={epoch} step={step}',flush=True)
                continue
            if training:optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type,enabled=args.amp and device.type=='cuda'):
                den=x-model(x);loss=masked_smooth_l1_loss(den,t,m)
            if not torch.isfinite(loss):raise FloatingPointError('Non-finite loss')
            if training:
                scaler.scale(loss).backward()
                if args.grad_clip>0:
                    scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),args.grad_clip,error_if_nonfinite=False)
                scaler.step(optimizer);scaler.update()
            metrics=compute_batch_metrics(den.detach(),t,x,m,loss)
            update_running_sums(running,metrics)
            if step%50==0 or step==len(loader):
                elapsed=time.monotonic()-start
                print(f'{"train" if training else "val"} epoch={epoch}/{args.epochs} step={step}/{len(loader)} '
                      f'loss={metrics["loss"]:.6f} psnr={metrics["psnr"]:.2f} elapsed={elapsed:.1f}s',flush=True)
                if training:
                    atomic_json(Path(args.out_dir)/'progress.json',dict(stage='training',epoch=epoch,total_epochs=args.epochs,
                        step=step,steps_per_epoch=len(loader),elapsed_epoch_seconds=elapsed,
                        estimated_epoch_seconds=elapsed/step*len(loader),updated_at=datetime.now().isoformat()))
    return finalize_running_sums(running)


def train_one_epoch(model,loader,optimizer,scaler,device,args,epoch):
    return run_epoch(model,loader,device,args,epoch,optimizer,scaler)


@torch.no_grad()
def validate(model,loader,device,args):
    return run_epoch(model,loader,device,args)


def append_log_csv(path,row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    exists=path.exists()
    if exists:
        with path.open(encoding='utf-8',newline='') as f:
            if next(csv.reader(f))!=list(row):raise ValueError('Log schema mismatch')
    with path.open('a',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(row))
        if not exists:w.writeheader()
        w.writerow(row)


def main():
    args=parse_args();set_seed(args.seed)
    if not args.out_dir:
        args.out_dir=str(Path(args.resume).resolve().parent.parent) if args.resume else str(Path('runs')/datetime.now().strftime('%Y%m%d_%H%M%S'))
    out=Path(args.out_dir).resolve();args.out_dir=str(out)
    for name,folder in [('checkpoint_dir','checkpoints'),('log_dir','logs'),('preview_dir','preview')]:
        setattr(args,name,str(Path(getattr(args,name)).resolve()) if getattr(args,name) else str(out/folder))
    checkpoints,logs,preview=map(Path,(args.checkpoint_dir,args.log_dir,args.preview_dir))
    for path in (out,checkpoints,logs,preview):path.mkdir(parents=True,exist_ok=True)
    if not args.resume and ((logs/'train_args.json').exists() or any(checkpoints.glob('*.pth')) or (logs/'train_log.csv').exists()):
        raise FileExistsError('Existing experiment outputs; use a new out_dir or --resume')
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA required but unavailable')
    torch.set_num_threads(4)
    contract=training_contract(args)
    contract['scheduler']={'name':args.scheduler,'epochs':args.epochs,'min_lr':args.min_lr,'initial_lr':args.lr}
    train_kwargs={k:getattr(args,k) for k in ('data_dir','split_json','summary_json','patch_h','patch_w','batch_size','num_workers','alpha_min','alpha_max','noise_scaling_factor','cache_mb')}
    train_loader=build_dataloader(**train_kwargs,split='train',epoch_size=args.train_epoch_size,pin_memory=device.type=='cuda')
    val_loader=build_dataloader(**train_kwargs,split='val',epoch_size=args.val_epoch_size,pin_memory=device.type=='cuda')
    model=make_model(args).to(device);optimizer=AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    scaler=torch.amp.GradScaler('cuda',enabled=args.amp and device.type=='cuda')
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs,eta_min=args.min_lr) if args.scheduler=='cosine' else None
    start_epoch,best_val,best_full=1,float('inf'),None
    if args.resume:
        ckpt=load_checkpoint(args.resume,model,optimizer,scaler,device,scheduler,contract)
        start_epoch,best_val,best_full=ckpt['epoch']+1,ckpt['best_val_loss'],ckpt.get('best_full_loss')
        log_path=logs/'train_log.csv'
        if log_path.exists():
            with log_path.open(encoding='utf-8',newline='') as f:
                previous=list(csv.DictReader(f))
            if previous and int(previous[-1]['epoch'])>ckpt['epoch']:
                raise ValueError('Checkpoint predates logged epochs; use the latest checkpoint')
    atomic_json(logs/'train_args.json',vars(args));atomic_json(out/'contract.json',contract)
    atomic_json(out/'validation_patches.json',val_loader.dataset.evaluation_manifest())
    print(f'Device={device}, parameters={count_parameters(model):,}, epochs={args.epochs}, run={out}',flush=True)
    for epoch in range(start_epoch,args.epochs+1):
        set_seed(args.seed+epoch)
        tick=time.monotonic();lr=optimizer.param_groups[0]['lr']
        train=run_epoch(model,train_loader,device,args,epoch,optimizer,scaler)
        val=run_epoch(model,val_loader,device,args,epoch)
        improved=val['loss']<best_val
        if improved:best_val=val['loss']
        full_improved=False
        if args.full_val_every>0 and (epoch%args.full_val_every==0 or epoch==args.epochs):
            from evaluate_unet import evaluate_profiles
            full=evaluate_profiles(model,device,args,split='val',out_dir=out/'full_validation'/f'epoch_{epoch:03d}')
            full_improved=best_full is None or full['loss']<best_full
            if full_improved:best_full=full['loss']
        if scheduler:scheduler.step()
        save_args=dict(model=model,optimizer=optimizer,scaler=scaler,epoch=epoch,best_val_loss=best_val,
                       args=args,scheduler=scheduler,contract=contract,best_full_loss=best_full)
        if improved:save_checkpoint(checkpoints/'best_unet.pth',**save_args)
        if full_improved:save_checkpoint(checkpoints/'best_full_unet.pth',**save_args)
        if args.save_every>0 and epoch%args.save_every==0:save_checkpoint(checkpoints/f'epoch_{epoch:03d}_unet.pth',**save_args)
        save_checkpoint(checkpoints/'last_unet.pth',**save_args)
        append_log_csv(logs/'train_log.csv',dict(epoch=epoch,**{'train_'+k:v for k,v in train.items()},
                     **{'val_'+k:v for k,v in val.items()},lr=lr,epoch_seconds=time.monotonic()-tick))
        if args.preview_every>0 and epoch%args.preview_every==0:save_preview(model,val_loader,device,epoch,preview)
        print(f'Epoch {epoch}/{args.epochs}: val PSNR={val["psnr"]:.3f}, identity={val["identity_psnr"]:.3f}, '
              f'gain={val["psnr_gain"]:.3f} dB, best_loss={best_val:.6g}',flush=True)
        atomic_json(out/'progress.json',dict(stage='epoch_complete',epoch=epoch,total_epochs=args.epochs,
                    metrics=val,best_val_loss=best_val,best_full_loss=best_full,updated_at=datetime.now().isoformat()))
    atomic_json(out/'training_complete.json',dict(epochs=args.epochs,best_val_loss=best_val,best_full_loss=best_full))


if __name__=='__main__':main()

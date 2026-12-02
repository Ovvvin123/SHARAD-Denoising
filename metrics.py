"""Pixel-weighted metrics: sums aggregate before the PSNR logarithm."""
import math
import torch
import torch.nn.functional as F


def masked_smooth_l1_loss(pred,target,mask,beta=0.05,eps=1e-8):
    valid=(mask>0) & torch.isfinite(pred) & torch.isfinite(target)
    if not torch.isfinite(pred[mask>0]).all():
        raise FloatingPointError('Non-finite prediction in valid region')
    if not valid.any():
        raise ValueError('No valid pixels in batch')
    return F.smooth_l1_loss(pred[valid].float(),target[valid].float(),beta=beta)


@torch.no_grad()
def compute_batch_metrics(denoised,target,noisy,mask,loss=None):
    valid=mask>0
    if not valid.any():
        raise ValueError('No valid pixels in metrics')
    d,t,n=denoised[valid].float(),target[valid].float(),noisy[valid].float()
    if not all(torch.isfinite(x).all() for x in (d,t,n)):
        raise FloatingPointError('Non-finite metric input')
    diff=d-t;identity=n-t
    # Double reduction avoids long-track accumulation drift.
    count=int(valid.sum().item())
    sse=diff.square().sum(dtype=torch.float64).item()
    sae=diff.abs().sum(dtype=torch.float64).item()
    loss_sum=F.smooth_l1_loss(d,t,reduction='sum',beta=0.05).item()
    values=dict(valid_pixels=count,sse=sse,sae=sae,loss_sum=loss_sum,
        identity_sse=identity.square().sum(dtype=torch.float64).item(),
        identity_sae=identity.abs().sum(dtype=torch.float64).item(),
        noisy_high_count=int((n>=.999).sum()),target_high_count=int((t>=.999).sum()),
        denoised_low_count=int((d<0).sum()),denoised_high_count=int((d>1).sum()))
    return {**values,**finalize_running_sums(values)}


SUM_KEYS=('valid_pixels','sse','sae','loss_sum','identity_sse','identity_sae',
          'noisy_high_count','target_high_count','denoised_low_count','denoised_high_count')

def update_running_sums(running,metrics,batch_size=None):
    for k in SUM_KEYS:
        running[k]=running.get(k,0)+metrics[k]


def finalize_running_sums(running):
    n=running.get('valid_pixels',0)
    if n<=0:
        raise ValueError('Cannot finalize empty evaluation')
    mse=running['sse']/n;identity_mse=running['identity_sse']/n
    out=dict(loss=running['loss_sum']/n,mae=running['sae']/n,mse=mse,
             psnr=-10*math.log10(max(mse,1e-12)),identity_mae=running['identity_sae']/n,
             identity_mse=identity_mse,identity_psnr=-10*math.log10(max(identity_mse,1e-12)),
             valid_pixels=int(n))
    for k,c in [('noisy_high_clip_ratio','noisy_high_count'),('target_high_clip_ratio','target_high_count'),
                ('denoised_low_ratio','denoised_low_count'),('denoised_high_ratio','denoised_high_count')]:
        out[k]=running[c]/n
    out['psnr_gain']=out['psnr']-out['identity_psnr']
    return out

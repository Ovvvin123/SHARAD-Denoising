import numpy as np
from PIL import Image

def shift_with_fill(column, shift):
    out = np.full(column.shape, np.nan, dtype=np.result_type(column.dtype, np.float32))
    if abs(shift) >= len(column):
        return out
    if shift > 0:
        out[shift:] = column[:-shift]
    elif shift < 0:
        out[:shift] = column[-shift:]
    else:
        out[:] = column
    return out


def top_correct(dat, fline, top, ep, dtt):
    """dat:   2-D radar matrix
    fline: first row of each column
    top:   top row of each column
    ep:    permittivity used for the correction
    dtt:   shift in pixels
    """
    vc = 300
    dt = 0.0375
    sdat = np.full(dat.shape, np.nan, dtype=np.float32)
    tdat = np.full(dat.shape, np.nan, dtype=np.float32)
    v1 = vc / np.sqrt(ep)
    dh0 = dt * v1 / 2
    ndat = dat.shape[1]
    maxline = np.max(fline)
    
    # first pass: shift every column
    for i in range(ndat):
        shift_val = int(round(maxline - fline[i] - dtt))
        sdat[:, i] = shift_with_fill(dat[:, i], shift_val)
    
    # shift for the top correction
    dtop = np.max(top) - top
    shftop = np.round(dtop / dh0).astype(int)
    
    for i in range(ndat):
        tdat[:, i] = shift_with_fill(sdat[:, i], shftop[i])
    
    return tdat

def fig_id_track_holt2010(ID, par_path, rgram_path, browse_path):
    # parameters
    par = np.loadtxt(par_path)
    
    # images
    dat = np.array(Image.open(rgram_path))
    smdat = np.array(Image.open(browse_path))
    
    tdat = top_correct(dat, par[:, 3], par[:, 2], 3.15, 400)
    smtdat = top_correct(smdat, par[:, 3], par[:, 2], 3.15, 400)
    
    # along-track distance on a sphere
    R = 3376  # Mars radius, km
    lat = par[:, 0]
    lon = par[:, 1]
    dis1 = np.zeros(lon.shape[0])
    for i in range(1, len(dis1)):
        # haversine
        dlat = np.radians(lat[i] - lat[i-1])
        dlon = np.radians(lon[i] - lon[i-1])
        a = np.sin(dlat/2)**2 + np.cos(np.radians(lat[i])) * np.cos(np.radians(lat[i-1])) * np.sin(dlon/2)**2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        dis1[i] = dis1[i-1] + R * c
    
    # vertical axis
    ytop = np.arange(dat.shape[0])
    ytop = ytop * 0.0375 * 300 / np.sqrt(3.15) / 2
    
    return tdat, smtdat, dis1, ytop

fig_id_track_holt2010, top_correct
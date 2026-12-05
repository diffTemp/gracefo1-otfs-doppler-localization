import numpy as np

def sample_numpy(x,positions,half=96):
    """193-term Hann-windowed sinc; zero outside the finite input buffer.

    Positions are zero-based in Python (MATLAB positions minus one).
    """
    x=np.asarray(x,dtype=complex);base=np.floor(positions).astype(np.int64)
    y=np.zeros(len(positions),complex);normalization=np.zeros(len(positions))
    for offset in range(-half,half+1):
        idx=base+offset;d=positions-idx
        w=np.sinc(d)*(.5+.5*np.cos(np.pi*d/(half+1)))
        normalization+=w;valid=(idx>=0)&(idx<len(x))
        y[valid]+=w[valid]*x[idx[valid]]
    return y/normalization

def _sample_accelerated(x,positions,half):
    # sin(pi*(fraction-offset)) and cos(a-b) remove 193 transcendental
    # evaluations per sample. Summation order and the window are unchanged.
    offsets=np.arange(-half,half+1)
    cos_offset=np.cos(np.pi*offsets/(half+1))
    sin_offset=np.sin(np.pi*offsets/(half+1))
    y=np.zeros(len(positions),np.complex128)
    for j in range(len(positions)):
        base=int(np.floor(positions[j]));fraction=positions[j]-base
        sin_fraction=np.sin(np.pi*fraction)/np.pi
        ca=np.cos(np.pi*fraction/(half+1));sa=np.sin(np.pi*fraction/(half+1))
        value=0.+0.j;normalization=0.
        for k in range(len(offsets)):
            offset=offsets[k];distance=fraction-offset
            sinc_value=1. if distance==0 else sin_fraction*(1. if offset%2==0 else -1.)/distance
            weight=sinc_value*(.5+.5*(ca*cos_offset[k]+sa*sin_offset[k]))
            normalization+=weight;index=base+offset
            if 0<=index<len(x):value+=weight*x[index]
        y[j]=value/normalization
    return y

try:
    from numba import njit
    _sample_accelerated=njit(cache=True,fastmath=False)(_sample_accelerated)
    INTERPOLATION_BACKEND='numba, exact window, trigonometric identities, no fastmath'
except ImportError:
    _sample_accelerated=None
    INTERPOLATION_BACKEND='numpy original vectorized window'

def sample(x,positions,half=96):
    if _sample_accelerated is None:return sample_numpy(x,positions,half)
    return _sample_accelerated(np.asarray(x,dtype=np.complex128),np.asarray(positions,dtype=np.float64),half)


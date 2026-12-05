"""NumPy/SciPy port of v2_frame/modulate/demodulate/receive/decode.

Fixed information bits and public protocol sequences are exported test inputs;
payload, LDPC parity, QAM mapping and OTFS samples are regenerated in Python.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.signal import fftconvolve

DATA = Path(__file__).resolve().parent/'data'

def sfft(x):
    n,m=x.shape
    return np.sqrt(m/n)*np.fft.ifft(np.fft.fft(x,axis=0),axis=1)

def modulate(dd, cp):
    n,m=dd.shape
    tf=np.sqrt(n/m)*np.fft.fft(np.fft.ifft(dd,axis=0),axis=1)
    x=np.fft.ifft(tf,axis=0)*np.sqrt(n)
    return np.vstack((x[-cp:,:],x)).ravel(order='F')

def demodulate(x,c):
    block=x.reshape((int(c['n']+c['cp']),int(c['m'])),order='F')
    return sfft(np.fft.fft(block[int(c['cp']):],axis=0)/np.sqrt(c['n']))

@lru_cache(maxsize=1)
def coding_inputs():
    a=loadmat(DATA/'protocol_60s.mat',simplify_cells=True)
    h=a['H'].tocsr().astype(np.int32)
    k=h.shape[1]-h.shape[0]
    b=h[:,k:]
    from scipy.sparse import diags
    expected=diags([np.ones(b.shape[0]),np.ones(b.shape[0]-1)],[0,-1],format='csr')
    assert (b!=expected).nnz==0, 'DVB-S2 accumulator structure differs'
    return h,np.asarray(a['permutation'],dtype=int)-1,np.asarray(a['qam16'])

def encode(bits):
    h,_,_=coding_inputs()
    k=bits.shape[0]
    parity=np.mod(np.cumsum(h[:,:k]@bits,axis=0),2)
    out=np.vstack((bits,parity)).astype(np.int8)
    assert not np.any((h@out)%2)
    return out

@lru_cache(maxsize=2)
def frame(case=60):
    reference=loadmat(DATA/f'protocol_{case}s.mat',simplify_cells=True)['f']
    f=dict(reference); c=f['config']; meta=f['meta']
    n,m,cp=int(c['n']),int(c['m']),int(c['cp'])
    h,permutation,constellation=coding_inputs()
    bits=np.asarray(f['infoBits'],dtype=np.int32)
    encoded=encode(bits).ravel(order='F')
    capacity=int(meta['transmittedDataBits'])
    padded=np.pad(encoded,(0,capacity-len(encoded)))
    interleaved=padded[permutation]
    symbols=constellation[interleaved.reshape(-1,4)@np.array([8,4,2,1])]
    data_idx=np.asarray(f['dataIdx'],dtype=int)-1
    flat=np.zeros(n*m,dtype=complex);flat[data_idx]=symbols
    pilot_idx=(int(c['pilotK'])-1)*n+int(c['pilotL'])-1
    flat[pilot_idx]=np.sqrt(10**(c['boostDb']/10)*np.mean(abs(symbols)**2))
    normalization=np.sqrt((len(data_idx)+1)/np.sum(abs(flat)**2))
    dd=flat.reshape((n,m),order='F')*normalization
    initial=modulate(dd,cp)
    scale=c['payloadRms']/np.sqrt(np.mean(abs(initial)**2))
    dd*=scale
    payload=modulate(dd,cp)
    tx=np.asarray(reference['txIQ'],dtype=np.complex64).copy()
    # Known acquisition sequences are protocol inputs; only the payload is rebuilt.
    begin=int(meta['offsets']['payload'])
    tx[begin:begin+len(payload)]=payload.astype(np.complex64)
    diff=float(np.max(abs(tx-np.asarray(reference['txIQ']))))
    assert diff<1e-7, f'Waveform regeneration mismatch: {diff}'
    assert np.array_equal(padded,reference['paddedBits'])
    assert np.array_equal(interleaved,reference['interleavedBits'])
    f.update(txIQ=tx,txDD=dd,paddedBits=padded,interleavedBits=interleaved,
             symbolScale=normalization*scale,waveform_max_difference=diff)
    return f

def protocol(f):
    return {k:f[k] for k in ('config','meta','sync','trainingTF')}

def rolling(x,n):
    z=np.r_[0,np.cumsum(x)]
    return z[n:]-z[:-n]

def matlab_round(x):
    return np.sign(x)*np.floor(abs(x)+.5)

def receive(rx,f):
    c,meta=f['config'],f['meta'];rx=np.asarray(rx,dtype=np.complex128)
    lag=int(meta['repeatLen']);win=6*lag
    cor=rolling(rx[:-lag].conj()*rx[lag:],win)
    den=np.sqrt(np.maximum(rolling(abs(rx[:-lag])**2,win),0)*np.maximum(rolling(abs(rx[lag:])**2,win),0))
    good=(abs(cor)/np.maximum(den,1e-20)>.78)&(den>max(den.max()*.01,1e-20))
    edges=np.diff(np.r_[False,good,False].astype(int));time=np.arange(len(rx))/c['fs']
    n,cp,m=int(c['n']),int(c['cp']),int(c['m'])
    def fft_block(x,start,key,count):
        offset=start+int(meta['offsets'][key])-int(meta['fftAdvance'])
        block=x[offset:offset+count*(n+cp)].reshape((n+cp,count),order='F')
        return np.fft.fft(block[cp:,:],axis=0)/np.sqrt(n)
    for left,end in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
        if end-left<lag:continue
        coarse=np.angle(cor[left:end].sum())*c['fs']/(2*np.pi*lag)
        corrected=rx*np.exp(-2j*np.pi*coarse*time)
        lo=max(0,left+win-lag);hi=min(len(rx),end+int(meta['repeatCount'])*lag+int(meta['syncLen'])+lag)
        segment=corrected[lo:hi];sync=np.asarray(f['sync'])
        if len(segment)<len(sync):continue
        cc=fftconvolve(segment,np.conj(sync[::-1]),mode='valid')
        score=abs(cc)/np.sqrt(np.maximum(rolling(abs(segment)**2,len(sync))*np.sum(abs(sync)**2),1e-30))
        index=int(np.argmax(score));best=float(score[index]);start=lo+index-int(meta['offsets']['sync'])
        if best<.65 or start<0 or start+meta['numSamples']>len(rx):continue
        first=fft_block(corrected,start,'trainingStart',int(meta['trainingCount']))
        last=fft_block(corrected,start,'trainingEnd',int(meta['trainingCount']))
        adjacent=np.sum(first[:,:-1].conj()*first[:,1:])+np.sum(last[:,:-1].conj()*last[:,1:])
        short=np.angle(adjacent)/(2*np.pi*(n+cp)/c['fs'])
        gap=(meta['offsets']['trainingEnd']-meta['offsets']['trainingStart'])/c['fs']
        phase=np.angle(np.sum(np.mean(first,axis=1).conj()*np.mean(last,axis=1)))
        fine=(phase/(2*np.pi)+matlab_round(short*gap-phase/(2*np.pi)))/gap
        total=coarse+fine;corrected=rx*np.exp(-2j*np.pi*total*time)
        training=np.hstack((fft_block(corrected,start,'trainingStart',int(meta['trainingCount'])),fft_block(corrected,start,'trainingEnd',int(meta['trainingCount']))))
        H=np.mean(training,axis=1)/f['trainingTF']
        residual=training-H[:,None]*f['trainingTF'][:,None]
        noise=np.sum(abs(residual)**2,axis=1)/(training.shape[1]-1)
        weights=H.conj()/(abs(H)**2+max(np.mean(abs(H)**2)*1e-10,1e-30))
        dd=sfft(fft_block(corrected,start,'payload',m)*weights[:,None])
        return dict(rxDD=dd,cfoHz=float(total),startSampleZeroBased=start,syncScore=best,
                    noiseVarianceDD=max(float(np.mean(noise*abs(weights)**2)),1e-14),
                    trainingResidualSnrDb=float(10*np.log10(np.mean(abs(H*f['trainingTF'])**2)/max(np.mean(noise),1e-30))))
    raise ValueError('Frame acquisition failed')

def ldpc_decode(llr,max_iterations=25):
    """Log-domain sum-product decoding of the exported DVB-S2 parity matrix."""
    h,_,_=coding_inputs();cols=h.indices;starts=h.indptr[:-1];degree=np.diff(h.indptr)
    rows=np.repeat(np.arange(h.shape[0]),degree)
    hard=(llr<0).astype(np.int8)
    if not np.any((h@hard)%2):return hard
    q=llr[cols].copy()
    for _ in range(max_iterations):
        magnitude=np.clip(abs(q),1e-12,50)
        phi=-np.log(np.tanh(magnitude/2))
        sums=np.add.reduceat(phi,starts)
        negative=(q<0).astype(int);parity=np.add.reduceat(negative,starts)%2
        excluded=np.maximum(sums[rows]-phi,1e-15)
        r=np.where((parity[rows]-negative)%2,-1.,1.)*(-np.log(np.tanh(excluded/2)))
        posterior=llr+np.bincount(cols,weights=r,minlength=h.shape[1])
        hard=(posterior<0).astype(np.int8)
        if not np.any((h@hard)%2):break
        q=np.clip(posterior[cols]-r,-50,50)
    return hard

def decode(rx,f):
    _,permutation,constellation=coding_inputs()
    idx=np.asarray(f['dataIdx'],dtype=int)-1
    y=rx['rxDD'].ravel(order='F')[idx]/f['symbolScale']
    distance=abs(y[:,None]-constellation[None,:])**2
    labels=((np.arange(16)[:,None]>>np.array([3,2,1,0]))&1)
    hard=labels[np.argmin(distance,axis=1)].ravel()
    nv=max(rx['noiseVarianceDD']/f['symbolScale']**2,1e-10)
    llr=np.empty((len(y),4))
    for b in range(4):
        llr[:,b]=(np.min(distance[:,labels[:,b]==1],axis=1)-np.min(distance[:,labels[:,b]==0],axis=1))/nv
    deint=np.empty(llr.size);deint[permutation]=np.clip(llr.ravel(),-50,50)
    meta=f['meta'];ncw=int(meta['codewords']);cwlen=int(meta['codewordLength']);k=int(meta['informationBitsPerCodeword'])
    decoded=np.column_stack([ldpc_decode(deint[j*cwlen:(j+1)*cwlen],int(f['config']['ldpcIterations']))[:k] for j in range(ncw)])
    errors=int(np.count_nonzero(decoded!=f['infoBits']));mapped=int(np.count_nonzero(hard!=f['interleavedBits']))
    ref=f['txDD'].ravel(order='F')[idx];received=rx['rxDD'].ravel(order='F')[idx]
    return dict(preDecoderBer=mapped/len(hard),postDecoderBer=errors/decoded.size,
                informationBitErrors=errors,informationBitCount=decoded.size,mappedBitErrors=mapped,mappedBitCount=len(hard),
                evmPercent=float(100*np.sqrt(np.mean(abs(received-ref)**2)/np.mean(abs(ref)**2))))

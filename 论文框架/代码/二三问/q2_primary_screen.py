"""Reproduce the primary multi-evidence mask from the published calibration anchors."""


from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows
from scipy.ndimage import median_filter
from scipy.signal import find_peaks
from scipy.spatial import cKDTree
from python_calamine import CalamineWorkbook

from q2_process import HERE, read

WORKBOOKS = HERE.parents[2] / "赛题相关" / "数据"

@dataclass
class Heat:
    code: str
    raw: np.ndarray
    spectra_median: np.ndarray
    spectra_changed: np.ndarray



CHANNELS = ("累计氧量", "CO2", "CO")
SHORT = ("6B03205", "6B03270", "6C02057", "6C02059", "6C02107")
HELD = ("6B03206", "6B03271", "6C02058", "6C02060", "6C02108")


FLOORS = np.array([.7,.035,.085])
WIDTHS = (1,3,5,9,15,23,33)
LEVEL = (.965,.980,.990,.995)


def read_source(folder):
    entries = {}
    for path in sorted(folder.glob("*.xlsb")):
        with CalamineWorkbook.from_path(path) as book:
            heat = book.sheet_names[0]
            rows = book.get_sheet_by_index(0).to_python()[1:]
        np.testing.assert_array_equal([r[0] for r in rows], np.arange(1, len(rows)+1))
        spectra = np.asarray([r[1:-3] for r in rows], dtype=float)
        raw = np.asarray([r[-3:] for r in rows], dtype=float)
        assert spectra.shape == (len(raw), 2047) and raw.shape[1] == len(CHANNELS)
        assert np.isfinite(raw).all() and (raw >= 0).all()
        assert np.all(np.diff(raw[:, 0]) >= 0)
        entries[heat] = Heat(heat,raw,np.median(spectra,axis=1),
                             np.r_[False,np.any(spectra[1:] != spectra[:-1],axis=1)])
    assert set(entries) == set(SHORT+HELD) and sum(len(h.raw) for h in entries.values()) == 13589
    return entries


def bounds(values):
    changed = values[1:] != values[:-1]
    if values.ndim == 2:
        changed = changed.any(axis=1)
    return np.r_[0, np.flatnonzero(changed)+1, len(values)]


def common_hold(heat, raw):
    """Watch only shared gas holds while two independent upstream signals remain active."""
    positive = np.diff(raw[:,0])
    positive = positive[positive > 0]
    step = np.median(positive)
    edges = bounds(raw[:,1:])
    for a,b in zip(edges[:-1],edges[1:]):
        if a<24 or b>len(raw)-24 or b-a<18 or raw[a,1]<2 or raw[a,2]<5:
            continue
        spectrum = heat.spectra_median[a:b]
        active = (heat.spectra_changed[a+1:b].mean() >= .9
                  and np.ptp(spectrum) >= .2 * max(np.median(spectrum), 1))
        if raw[b-1,0]-raw[a,0] >= 3 * step and active:
            yield int(a),int(b)


def edges(x):
    same = x[1:] == x[:-1]
    same = same.all(axis=1) if x.ndim == 2 else same
    return np.r_[0, np.flatnonzero(~same)+1, len(x)]


def pearson_windows(blocks):
    centered=blocks-blocks.mean(axis=1,keepdims=True)
    den=np.sqrt((centered[:,:,0]**2).sum(axis=1)*(centered[:,:,1]**2).sum(axis=1))
    return (centered[:,:,0]*centered[:,:,1]).sum(axis=1)/np.maximum(den,1e-9)


previous = SimpleNamespace(edges=edges, pearson_windows=pearson_windows)


def project(score, starts, values, width):
    for k in range(width):
        np.maximum.at(score,starts+k,values)


def candidates(heat, x):
    n=len(x)
    matrix=np.zeros((n,3,6))
    increments=np.diff(x,axis=0,prepend=x[:1])
    q=np.array([np.median(abs(d[d!=0])) for d in increments.T])
    robust=np.maximum(FLOORS,.55*q)
    oxygen=increments[:,0]
    preceding=np.r_[oxygen[0],oxygen[:-1]]
    following=np.r_[oxygen[1:],oxygen[-1]]
    matrix[:,0,5]=np.maximum(oxygen,0)/q[0]
    cadence=(preceding<.16*q[0]) & (following<2.5*q[0])
    matrix[cadence,0,5]*=.55
    deviation=np.abs(oxygen-median_filter(oxygen,9,mode="nearest"))
    matrix[:,0,0]=deviation/(q[0]+median_filter(deviation,17,mode="nearest"))
    left_slope=np.r_[np.repeat(q[0],5),np.convolve(oxygen,np.ones(5)/5,mode="valid")[:-1]]
    matrix[:,0,2]=abs(oxygen-left_slope)/(q[0]+.4*left_slope.clip(0))
    matrix[:,0,1]=np.maximum(oxygen-1.45*q[0],0)/q[0]
    matrix[:,0,3]=np.maximum(-oxygen/q[0],0)*3

    for c in (1,2):
        y=x[:,c]
        d=increments[:,c]
        for span in (7,15,31):
            fitted=median_filter(y,span,mode="nearest")
            error=np.abs(y-fitted)
            spread=median_filter(error,span*2+1,mode="nearest")
            np.maximum(matrix[:,c,0], error/(1.4826*spread+robust[c]),out=matrix[:,c,0])

        for flank in (2,4,7):
            median=np.median(windows(y,flank),axis=1)
            a=np.arange(flank,n-flank+1)
            contrast=median[a]-median[a-flank]
            # Pair offsetting changes, with at least one observed jump supporting each boundary.
            peaks=find_peaks(abs(contrast),distance=max(flank-1,1),height=.65*robust[c])[0]
            for i,j in zip(peaks[:-1],peaks[1:]):
                if contrast[i]*contrast[j]>=0 or not 1<=a[j]-a[i]<=36:
                    continue
                if min(abs(contrast[i]),abs(contrast[j])) < .32*max(abs(contrast[i]),abs(contrast[j])):
                    continue
                start,stop=a[i],a[j]
                l,r=y[max(start-flank,0):start],y[stop:stop+flank]
                amp=min(abs(contrast[i]),abs(contrast[j]))
                if abs(np.median(l)-np.median(r)) > 1.1*amp:
                    continue
                strength=amp/(robust[c]+.25*np.median(abs(d[start-flank:stop+flank])))
                matrix[start:stop,c,1]=np.maximum(matrix[start:stop,c,1],strength)

        dmag=abs(d)
        for w in WIDTHS:
            flank=7 if w<10 else 11
            a=np.arange(flank,n-w-flank+1)
            b=a+w
            med=np.median(windows(y,flank),axis=1)
            quiet=np.quantile(windows(dmag,flank),.68,axis=1)
            left,right=med[a-flank],med[b]
            center=np.linspace(0,1,w+2)[1:-1]
            residual=windows(y,w)[a]-(left[:,None]+(right-left)[:,None]*center)
            m=np.median(residual,axis=1)
            consensus=np.mean(np.sign(residual)==np.sign(m[:,None]),axis=1)
            predicted=(.40*abs(right-left)/max(w/4,1))
            severity=abs(m)*np.maximum(2*consensus-1,0)/(robust[c]+np.maximum(quiet[a-flank],quiet[b])+predicted)
            project(matrix[:,c,2],a,severity,w)

        for a,b in zip(previous.edges(y)[:-1],previous.edges(y)[1:]):
            if a<8 or b>n-8 or b-a<4:
                continue
            p=np.searchsorted(np.sort(y),y[a],side="right")/n
            shoulder=min(y[a]-np.min(y[a-6:a]),y[a]-np.min(y[b:b+6]))
            if p>.82 and shoulder>robust[c]:
                strength=(shoulder/robust[c])*(.7+.3*p)*min((b-a)/5,1.6)
                np.maximum(matrix[a:b,c,5],strength,out=matrix[a:b,c,5])

    z=increments[:,1:]/robust[1:]
    for width in (9,15,23,33):
        blocks=windows(z,width,axis=0).transpose(0,2,1)
        rho=previous.pearson_windows(blocks)
        a=np.arange(width+3,len(rho)-width-3)
        reference=(rho[a-width]+rho[a+width])/2
        both=(np.count_nonzero(blocks[a],axis=1)>=max(4,width//4)).all(axis=1)
        variation=np.median(abs(blocks[a,:,1]),axis=1)
        evidence=np.maximum(abs(rho[a])-abs(reference),0)*np.minimum(1+variation,2.5)*both
        project(matrix[:,2,3],a,evidence,width)
    num=previous.edges(x[:,1:])
    for a,b in zip(num[:-1],num[1:]):
        if a<14 or b>n-14 or b-a<9 or not (x[a,1:]>[2,5]).all():
            continue
        opt=heat.spectra_median[a:b]
        light=np.ptp(opt)/max(np.median(opt),1)
        oxygen_trend=(x[b-1,0]-x[a,0])/q[0]
        side_change=np.ptp(x[np.r_[a-5:a,b:b+5],1:],axis=0)
        if oxygen_trend>=2.5 and light>=.09 and (side_change>=robust[1:]*.5).all():
            strength=(b-a)/4*(.8+min(light,.55))
            np.maximum(matrix[a:b,1:,5],strength,out=matrix[a:b,1:,5])
    return matrix


def descriptors(x, width):
    delta=np.diff(x,axis=0,prepend=x[:1])
    level=np.maximum(np.median(np.abs(delta),axis=0)*2,FLOORS)
    a=np.arange(12,len(x)-width-11)
    b=a+width
    bank=[]
    for c in range(3):
        y=x[:,c] if c else delta[:,0]
        v=windows(y,width)[a]
        sides=(np.mean(windows(y,8)[a-8],axis=1)+np.mean(windows(y,8)[b],axis=1))/2
        diff=windows(delta[:,c],width)[a]
        # Shape, local range, and departure from its own neighbourhood.
        feat=np.c_[np.median(v,axis=1)-sides, np.ptp(v,axis=1),np.max(abs(diff),axis=1),
                   np.mean(abs(diff),axis=1), v[:,0]-v[:,-1]]/level[c]
        bank.append(feat)
    return a,bank


def nearest_bank(data, ref, omitted=None):
    models={}
    for width in (7,17,29):
        points=[[] for _ in CHANNELS]
        for h in SHORT:
            if h==omitted:
                continue
            a,bank=descriptors(data[h].raw,width)
            for c,feat in enumerate(bank):
                stable=windows(ref[h][:,c],width)[a].mean(axis=1)>=.82
                points[c].append(feat[stable][::3])
        for c,blocks in enumerate(points):
            examples=np.vstack(blocks)
            center=np.median(examples,axis=0)
            scale=np.maximum(np.quantile(examples,.8,axis=0)-np.quantile(examples,.2,axis=0),.3)
            models[width,c]=(cKDTree((examples-center)/scale),center,scale)
    return models


def scores(heat, x, models):
    score=candidates(heat,x)
    for width in (7,17,29):
        a,bank=descriptors(x,width)
        for c,f in enumerate(bank):
            tree,center,scale=models[width,c]
            # Use the fifth neighbour rather than rewarding a single chance match.
            distance=tree.query((f-center)/scale,k=[5])[0][:,0]
            project(score[:,c,4],a,distance,width)
    return score


def calibrate(initial, ref):
    selected=np.vstack([initial[h][ref[h].any(axis=1)] for h in SHORT])
    thresholds={}
    for q in LEVEL:
        cutoff=[]
        for c in range(3):
            rows=np.concatenate([initial[h][ref[h][:,c],c] for h in SHORT])
            values=np.quantile(rows,q,axis=0)
            cutoff.append(np.maximum(values,[.90,.55,.55,.14,.75,1.6]))
        thresholds[q]=np.array(cutoff)
    assert len(selected)>0
    return thresholds


def interval_evidence(x,heat):
    output=np.zeros_like(x,dtype=bool)
    d=np.diff(x,axis=0,prepend=x[:1])
    for c in (1,2):
        y=x[:,c]
        boundaries=edges(y)
        q=np.median(abs(d[d[:,c]!=0,c]))
        floor=max(q*.65,(.07,.15)[c-1])
        for a,b in zip(boundaries[:-1],boundaries[1:]):
            if a<10 or b>len(x)-10 or b-a<4:
                continue
            before,after=y[a-10:a],y[b:b+10]
            left=y[a]-np.median(before)
            right=y[a]-np.median(after)
            rising=y[a]-y[a-1]
            falling=y[b-1]-y[b]
            shoulders=(left>=floor and right>=floor and min(rising,falling)>=.25*floor)
            cap=np.quantile(np.r_[before,after],.78)
            if shoulders and y[a]>=cap and (b-a>=5 or min(left,right)>=1.6*floor):
                output[a:b,c]=True
    dx=d[:,1:]
    for w in (10,16,24):
        block=windows(dx,w,axis=0).transpose(0,2,1)
        rho=pearson_windows(block)
        a=np.arange(w+4,len(rho)-w-4)
        sides=np.maximum(abs(rho[a-w]),abs(rho[a+w]))
        varied=(np.count_nonzero(block[a],axis=1)>=max(4,w//3)).all(axis=1)
        valid=(x[a,1]>=3.5)&(x[a,2]>=8)&varied
        related=valid & (abs(rho[a])>=.70) & (abs(rho[a])-sides>=.23)
        for i in a[related]:
            output[i:i+w,2]=True
    for a,b in common_hold(heat,x):
        output[a:b,1:]=True
    return output


def relax(x,score,threshold):
    result=(score>=threshold[.965]).any(axis=2)
    d=np.diff(x[:,0],prepend=x[0,0])
    q=np.median(d[d>0])
    result[(d>0)&(d<2.6*q),0]=False
    for c in (1,2):
        boundaries=edges(x[:,c])
        for a,b in zip(boundaries[:-1],boundaries[1:]):
            if 2<=b-a<=6:
                votes=score[a:b,c,:3]>=threshold[.965][c,:3]
                result[a:b,c]&=(votes.sum(axis=1)>=2)|(score[a:b,c,5]>=threshold[.995][c,5])
    return result


def verify_primary():
    data=read_source(WORKBOOKS)
    with np.load(HERE/"数据/筛查选型参考.npz",allow_pickle=False) as frozen:
        refs={h:frozen[h] for h in data}
    shared=nearest_bank(data,refs)
    initial={h:scores(obj,obj.raw,nearest_bank(data,refs,h) if h in SHORT else shared)
             for h,obj in data.items()}
    threshold=calibrate(initial,refs)
    verified={h:relax(obj.raw,initial[h],threshold)|interval_evidence(obj.raw,obj) for h,obj in data.items()}
    for row in read(HERE/"数据/十炉筛查与复核逐点.csv"):
        h=row["炉次"]
        i=int(row["采样行"])-1
        for c,ch in enumerate(CHANNELS):
            assert verified[h][i,c]==(row[ch+"_筛查标记"] in ("主筛查","主辅共同"))
    total=sum(int(x.sum()) for x in verified.values())
    assert total==4307
    print(f"主筛查逐点复算一致：{total} 个候选读数。")


if __name__=="__main__":
    verify_primary()

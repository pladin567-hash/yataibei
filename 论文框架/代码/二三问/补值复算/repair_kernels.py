"""Fitting kernels used by the reported masked-signal experiments."""

import numpy as np
from scipy.linalg import solve


def robust_poly(ix,v,t,degree):
    s=max(abs(ix-t.mean()).max(),1)
    x=(ix-t.mean())/s
    design=np.polynomial.polynomial.polyvander(x,degree)
    y=v-np.median(v)
    wx=np.maximum(.12,(1-np.minimum(abs(x),1.)**2)**2)
    for _ in range(4):
        beta=np.linalg.lstsq(design*wx[:,None],y*wx,rcond=None)[0]
        resid=y-design@beta
        sigma=max(1e-6,1.4826*np.median(abs(resid-np.median(resid))))
        wx=np.maximum(.12,(1-np.minimum(abs(x),1.)**2)**2)/np.sqrt(np.maximum(1,abs(resid)/(1.5*sigma)))
    return np.polynomial.polynomial.polyval((t-t.mean())/s,beta)+np.median(v)


def kalman_bridge(y,a,b,ix,s):
    transition=np.array([[1.,1.],[0.,1.]])
    drift=np.diag([.18,.035])
    noise=.30
    start,stop=int(ix[0]),int(ix[-1])+1
    med=y[start]
    observations=(y[start:stop]-med)/s
    pos=np.array([0.,0.])
    cov=np.diag([.30,1.])
    means=[]
    variances=[]
    predictions=[]
    prior=[]
    for ob in observations:
        pos=transition@pos
        cov=transition@cov@transition.T+drift
        predictions.append(pos.copy())
        prior.append(cov.copy())
        if np.isfinite(ob):
            gain=cov[:,0]/(cov[0,0]+noise)
            pos=pos+gain*(ob-pos[0])
            cov=cov-np.outer(gain,cov[0])
        means.append(pos.copy())
        variances.append(cov.copy())
    for i in range(len(means)-2,-1,-1):
        gain=np.linalg.solve(prior[i+1],transition@variances[i]).T
        means[i]+=gain@(means[i+1]-predictions[i+1])
    return med+s*np.asarray(means)[a-start:b-start,0]


def gaussian_bridge(ix,v,t,left,right):
    def kernel(a,b):
        dist=np.sqrt(3)*abs(a[:,None]-b[None,:])/6.
        return (1+dist)*np.exp(-dist)
    base=lambda x: v[ix==left][0]+(x-left)*(v[ix==right][0]-v[ix==left][0])/(right-left)
    coef=solve(kernel(ix,ix)+.10*np.eye(len(ix)),v-base(ix),assume_a="pos")
    return base(t)+kernel(t,ix)@coef


def companion(y,ix,t,c,left,right):
    other=[k for k in range(3) if k!=c and np.isfinite(y[np.r_[t,left,right],k]).all()]
    if not other:
        return None
    fit=ix[np.isfinite(y[ix][:,other]).all(axis=1)]
    if len(fit)<10:
        return None
    anchors=y[[left,right]]
    def deviations(query):
        w=(query-left)/(right-left)
        return y[query]-(anchors[0]+w[:,None]*(anchors[1]-anchors[0]))
    dev=deviations(fit)
    norms=np.maximum(np.std(dev[:,other],axis=0),.01)
    design=dev[:,other]/norms
    beta=np.linalg.solve(design.T@design+8*np.eye(len(other)),design.T@dev[:,c])
    return np.interp(t,[left,right],y[[left,right],c])+deviations(t)[:,other]/norms@beta

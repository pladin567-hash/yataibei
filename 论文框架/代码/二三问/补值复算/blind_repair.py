"""Validate complete-gap transfer among heats, then fill only qualified strata."""

from collections import Counter, defaultdict
import json

import numpy as np
from scipy.interpolate import Akima1DInterpolator, PchipInterpolator

from mask_all import CHANNELS, HELD, HERE, SHORT, extract, load_masked, ranges, write_csv
from repair_kernels import companion, gaussian_bridge, kalman_bridge, robust_poly

CRITERIA=(.90,12,3)
SEEDS={"几何预演":564130,"选型":752280,"留炉盲测":705302,"留炉另外布点":608403}
METHODS=("时间线性","保形PCHIP","改良Akima","稳健局部直线","稳健局部二次","Matérn高斯过程",
         "局部趋势卡尔曼","同炉相似段","跨炉相似段","跨信号岭回归","氧量进度线性","计量更新节律",
         "端点均值","多法中位数")


def stratum(gap):
    return CHANNELS[gap.channel],gap.tag


def estimate_scale(data):
    scale=[]
    for c in range(3):
        deltas=np.concatenate([abs(np.diff(data[h].used[:,c])) for h in SHORT])
        scale.append(float(np.median(deltas[np.isfinite(deltas)&(deltas>0)])))
    return np.asarray(scale)


def tolerances(y,c,scale):
    if c==0:
        return np.full(len(y),.5*scale[c])
    return np.maximum(.10,.02*abs(y))


def safe_anchors(matrix,a,b,c):
    y=matrix[:,c]
    left=np.flatnonzero(np.isfinite(y[max(a-90,0):a]))+max(a-90,0)
    right=np.flatnonzero(np.isfinite(y[b:min(b+90,len(y))]))+b
    if min(len(left),len(right))<3:
        return None
    return np.r_[left[-14:],right[:14]],int(left[-1]),int(right[0])


def donor_windows(heats,c,n):
    result=[]
    for data in heats:
        y=data.used[:,c]
        available=np.isfinite(y)
        all_true=np.convolve(available,np.ones(n+8,dtype=int),mode="valid")==n+8
        start=np.flatnonzero(all_true)
        if start.size:
            result.append((data.code,(start+(n+8)/2)/len(y),start,np.lib.stride_tricks.sliding_window_view(y,n+8)[start]))
    return result


def analog_estimate(pools,heat,visible,l,r,c,s,inside_same):
    n=r-l-1
    q=np.r_[np.arange(l-3,l+1),np.arange(r,r+4)]
    if q.min()<0 or q.max()>=len(visible):
        return None
    depths=visible[q,c]
    active=np.isfinite(depths)
    if active[:4].sum()<2 or active[4:].sum()<2:
        return None
    t=(l+r)/2/len(visible)
    offsets=q-(l-3)
    ends=np.r_[np.full(4,depths[3]),np.full(4,depths[4])]
    predictions=[]
    distances=[]
    for donor,phase,start,bank in pools:
        same=donor==heat
        if same!=inside_same:
            continue
        ok=abs(phase-t)<=.15
        if same:
            ok &= (start+n+8<=l-3)|(start>=r+4)
        bank=bank[ok]
        if not len(bank):
            continue
        y0,y1=bank[:,3],bank[:,4+n]
        level=np.c_[np.tile(y0[:,None],(1,4)),np.tile(y1[:,None],(1,4))]
        discrepancy=bank[:,offsets]-level-(depths-ends)
        score=(np.abs(discrepancy[:,active]).mean(axis=1)+.4*abs((y1-y0)-(depths[4]-depths[3])))/s
        score+=3*abs(phase[ok]-t)
        chosen=np.argsort(score)[:8]
        w=np.arange(1,n+1)/(n+1)
        time_shape=bank[chosen,4:4+n]-(y0[chosen,None]+(y1[chosen]-y0[chosen])[:,None]*w)
        predictions.extend(time_shape)
        distances.extend(score[chosen])
    if len(predictions)<3:
        return None
    chosen=np.argsort(distances)[:8]
    rate=np.arange(1,n+1)/(n+1)
    return depths[3]+(depths[4]-depths[3])*rate+np.median(np.asarray(predictions)[chosen],axis=0)


def update_clock(y,ix,l,r,t,step):
    increment=y[r]-y[l]
    count=int(round(increment/step))
    if count<1 or abs(increment-count*step)>.42*step:
        return None
    left=ix[ix<=l]
    right=ix[ix>=r]
    observed=np.r_[left[np.r_[False,np.diff(y[left])>step*.45]],right[np.r_[False,np.diff(y[right])>step*.45]]]
    observed=np.r_[observed, r] if y[r]>y[l] else observed
    best=None
    for period in (1,2,3,4):
        for offset in range(period):
            schedule=np.arange(l+1,r+1)
            events=schedule[schedule%period==offset]
            if len(events)!=count:
                continue
            cost=np.sum(np.minimum((observed-offset)%period,(offset-observed)%period))
            cost+=.07*period
            if best is None or cost<best[0]:
                best=(cost,events)
    if best is None:
        return None
    return y[l]+increment/count*np.searchsorted(best[1],t,side="right")


def predictors(matrix,a,b,c,scale,code,cache,data):
    known=safe_anchors(matrix,a,b,c)
    if known is None:
        return {}
    ix,l,r=known
    y=matrix[:,c]
    v=y[ix]
    t=np.arange(a,b)
    base=np.interp(t,[l,r],y[[l,r]])
    s=scale[c]
    values={
        "时间线性":base,"端点均值":np.full(b-a,(y[l]+y[r])/2),
        "保形PCHIP":PchipInterpolator(ix,v)(t),
        "改良Akima":Akima1DInterpolator(ix,v,method="makima")(t),
        "稳健局部直线":robust_poly(ix,v,t,1),
        "稳健局部二次":robust_poly(ix,v,t,2),
        "Matérn高斯过程":gaussian_bridge(ix,v,t,l,r),
        "局部趋势卡尔曼":kalman_bridge(y,a,b,ix,s),
    }
    if c==0:
        values["计量更新节律"]=update_clock(y,ix,l,r,t,s)
    else:
        covariates=matrix.copy()
        time=np.arange(len(y))
        for k in (j for j in range(3) if j!=c):
            good=np.flatnonzero(np.isfinite(matrix[:,k]))
            covariates[:,k]=np.interp(time,good,matrix[good,k])
        values["跨信号岭回归"]=companion(covariates,ix,t,c,l,r)
        u=covariates[:,0]
        if u[r]>u[l]:
            f=np.clip((u[t]-u[l])/(u[r]-u[l]),0,1)
            values["氧量进度线性"]=y[l]+f*(y[r]-y[l])
    n=r-l-1
    key=(code,c,n)
    if key not in cache:
        donors=[data[h] for h in dict.fromkeys((code,*SHORT))]
        cache[key]=donor_windows(donors,c,n)
    for label,same in (("同炉相似段",True),("跨炉相似段",False)):
        vhat=analog_estimate(cache[key],code,matrix,l,r,c,s,same)
        if vhat is not None:
            values[label]=vhat[t-l-1]
    lo,hi=(y[l],y[r]) if c==0 else (max(0.,float(v.min())-s),float(v.max())+s)
    pred={}
    for name,z in values.items():
        if z is None or not np.isfinite(z).all():
            continue
        z=np.clip(z,lo,hi)
        pred[name]=np.maximum.accumulate(z) if c==0 else z
    stable=[pred[name] for name in ("时间线性","保形PCHIP","稳健局部二次","局部趋势卡尔曼","跨信号岭回归") if name in pred]
    pred["多法中位数"]=np.median(stable,axis=0)
    return pred


def hide_template(heat,gap,a):
    b=a+gap.width
    cut=heat.used.copy()
    cut[a:b][gap.geometry]=np.nan
    # Extend across an observed update run if its twins could disclose the hidden value.
    for c in range(3):
        for u,v in ranges(gap.geometry[:,c]):
            l,r=a+u,a+v
            while l and heat.raw[l-1,c]==heat.raw[l,c]:
                l-=1
            while r<len(cut) and heat.raw[r-1,c]==heat.raw[r,c]:
                r+=1
            cut[l:r,c]=np.nan
    return cut


def design(data,heats,stage,repeats,templates=None,reserve=None):
    rng=np.random.default_rng(SEEDS[stage])
    plan=[]
    counts=[]
    used=defaultdict(set)
    for h,c,n,a in (reserve or ()):
        used[h,c,n].add(a)
    precomputed={}
    originals=[g for h in heats for g in extract(data[h])] if templates is None else templates
    for idx,g in enumerate(originals):
        c,n=g.channel,g.width
        center=(g.first+g.stop)/2/len(data[g.heat].used)
        taken=0
        candidates=[]
        for name in rng.permutation(heats):
            obj=data[name]
            key=(name,c,n)
            if key not in precomputed:
                summed=np.convolve(obj.reference[:,c],np.ones(n,dtype=int),mode="valid")
                finite=np.convolve(np.isfinite(obj.used[:,c]),np.ones(n,dtype=int),mode="valid")
                precomputed[key]=np.flatnonzero((summed>=int(np.ceil(n*.70)))&(finite==n))
            a=precomputed[key]
            a=a[(a>=8)&(a+n<len(obj.used)-8)]
            match=np.abs((a+n/2)/len(obj.used)-center)<=.20
            if match.any():
                candidates.extend((name,int(x)) for x in rng.permutation(a[match])[:100])
        for pos in rng.permutation(len(candidates)):
            name,a=candidates[pos]
            if a in used[name,c,n]:
                continue
            obj=data[name]
            if not np.isfinite(obj.used[a:a+n][g.geometry]).all():
                continue
            cut=hide_template(obj,g,a)
            spec=safe_anchors(cut,a,a+n,c)
            if spec is None:
                continue
            _,l,r=spec
            if a-l-1+r-(a+n)>max(7,int(n*.30)):
                continue
            plan.append((idx,g,name,a,l,r))
            used[name,c,n].add(a)
            taken+=1
            if taken==repeats:
                break
        counts.append(dict(批次=stage,源炉次=g.heat,信号=CHANNELS[c],源首行=g.first+1,源末行=g.stop,
                           分组=g.tag,区间长=n,伴随缺值=int(g.geometry.sum()-g.width),匹配案例=taken))
    return plan,counts


def placements(plan):
    return [(h,g.channel,g.width,a) for _,g,h,a,_,_ in plan]


def score(data,plan,scale,stage,cache):
    result=[]
    for idx,g,h,a,l,r in plan:
        c=g.channel
        b=a+g.width
        obj=data[h]
        visible=hide_template(obj,g,a)
        assert np.isnan(visible[a:b,c]).all()
        selected=obj.reference[a:b,c]
        truth=obj.raw[a:b,c][selected]
        allowed=tolerances(truth,c,scale)
        for name,pred in predictors(visible,a,b,c,scale,h,cache,data).items():
            error=abs(pred[selected]-truth)
            result.append(dict(批次=stage,试验炉=h,信号=CHANNELS[c],分组=g.tag,模板编号=idx,
                               起始读数=a+1,末尾读数=b,左锚=l+1,右锚=r+1,方法=name,
                               评分点=len(truth),达标点=int((error<=allowed).sum()),平均绝对误差=float(error.mean()),
                               相对容差最大偏差=float((error/allowed).max()),
                               总误差=float(error.sum()),误差向量=error))
    return result


def aggregate(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["批次"],r["信号"],r["分组"],r["方法"]].append(r)
    out=[]
    for (stage,ch,group,name),r in groups.items():
        points=sum(x["评分点"] for x in r)
        hits=sum(x["达标点"] for x in r)
        cases=sum(x["达标点"]==x["评分点"] for x in r)
        errors=np.concatenate([x["误差向量"] for x in r])
        out.append(dict(批次=stage,信号=ch,分组=group,方法=name,炉数=len({x["试验炉"] for x in r}),
                        案例数=len(r),评分点=points,达标点=hits,达标率=hits/points,整段达标数=cases,
                        MAE=float(errors.mean()),P90=float(np.quantile(errors,.90))))
    return out


def select(rows):
    baseline={(r["信号"],r["分组"]):r["案例数"] for r in rows if r["方法"]=="时间线性"}
    result={}
    for r in rows:
        key=(r["信号"],r["分组"])
        if r["炉数"]<3 or r["案例数"]<12 or r["案例数"]<.95*baseline[key]:
            continue
        if key not in result or (r["达标率"],-r["MAE"])>(result[key]["达标率"],-result[key]["MAE"]):
            result[key]=r
    return result


def qualified(r,baseline):
    rate,cases,heats=CRITERIA
    return (r["达标率"]>=rate and r["案例数"]>=cases and r["炉数"]>=heats
            and baseline is not None and r["案例数"]>=.95*baseline["案例数"])


def output(data,names,approved,scale,cache,additional=None):
    audit=[]
    complete=[]
    dense=[]
    repaired=0
    for code,obj in data.items():
        x=obj.used.copy()
        label=np.where(obj.masked,"待补空白","保留原始观测").astype("<U28")
        for g in extract(obj):
            a,b,c=g.first,g.stop,g.channel
            key=stratum(g)
            name=names.get(key,"")
            action="保留空白"
            rate=approved[key]["达标率"] if key in approved else ""
            basis="首轮分型" if key in approved else ""
            if key in approved:
                pred=predictors(obj.used,a,b,c,scale,code,cache,data).get(name)
            elif additional is not None:
                pred,name,rate=additional(g,obj.used)
                basis="定向补充盲测" if pred is not None else ""
            else:
                pred=None
            if pred is not None:
                x[a:b,c]=pred
                label[a:b,c]=name+"估计"
                repaired+=g.width
                action="已回填"
            audit.append(dict(炉次=code,信号=CHANNELS[c],首行=a+1,末行=b,行数=g.width,分组=g.tag,
                              拟用方法=name,处置=action,回填依据=basis,段盲测达标率=rate))
        assert np.array_equal(x[~obj.masked],obj.raw[~obj.masked])
        assert np.all(np.diff(x[np.isfinite(x[:,0]),0])>=-1e-10)
        y=np.full((2*len(x)-1,3),np.nan)
        for c in range(3):
            for a,b in ranges(np.isfinite(x[:,c])):
                ix=np.arange(a,b)
                if b-a==1:
                    y[2*a,c]=x[a,c]
                else:
                    y[2*a:2*b-1,c]=PchipInterpolator(ix,x[a:b,c])(np.arange(2*a,2*b-1)/2)
        np.testing.assert_allclose(y[::2],x,atol=1e-10,equal_nan=True)
        for j in range(len(x)):
            row=dict(炉次=code,采样行=j+1,标称时间秒=j*.5)
            for c,ch in enumerate(CHANNELS):
                row[ch+"_处理值"]=x[j,c] if np.isfinite(x[j,c]) else ""
                row[ch+"_来源"]=label[j,c]
            complete.append(row)
        for j,v in enumerate(y):
            row=dict(炉次=code,标称时间秒=j*.25)
            for c,ch in enumerate(CHANNELS):
                row[ch+"_曲线值"]=v[c] if np.isfinite(v[c]) else ""
                row[ch+"_状态"]=("未跨越待补区间" if not np.isfinite(v[c]) else
                                  "含估计支撑" if any("估计" in q for q in label[max(0,j//2-1):j//2+3,c]) else "实测支撑")
            dense.append(row)
    assert len(complete)==13589 and len(dense)==27168
    assert sum(r[ch+"_处理值"]=="" for r in complete for ch in CHANNELS)==4415-repaired
    write_csv(HERE/"经盲测达标后回填数据.csv",complete)
    write_csv(HERE/"实际缺口处置清单.csv",audit)
    write_csv(HERE/"分段保形连续结果_0p25秒.csv",dense)
    return repaired


def main():
    data=load_masked()
    scale=estimate_scale(data)
    freeze=dict(烟气绝对误差容限="max(0.10, 实测绝对值×2%)",累计氧量容限=float(scale[0]/2),
                最低点达标率=CRITERIA[0],最低缺口案例=CRITERIA[1],最低留出炉数=CRITERIA[2],种子=SEEDS)
    (HERE/"盲测达标规则.json").write_text(json.dumps(freeze,ensure_ascii=False,indent=2),encoding="utf-8")
    pilot=[]
    for heats in (SHORT,HELD):
        _,counts=design(data,heats,"几何预演",1)
        pilot+=counts
    write_csv(HERE/"同形遮蔽可落点核验.csv",pilot)
    print("几何预演",sum(r["匹配案例"]>0 for r in pilot),len(pilot),flush=True)
    calibrate,used=design(data,SHORT,"选型",3)
    cache={}
    train=aggregate(score(data,calibrate,scale,"选型",cache))
    picked=select(train)
    names={k:r["方法"] for k,r in picked.items()}
    write_csv(HERE/"分型补法选型冻结.csv",list(picked.values()))
    print("冻结",names,flush=True)
    independent,held=design(data,HELD,"留炉盲测",4)
    test=aggregate(score(data,independent,scale,"留炉盲测",cache))
    additional,extra=design(data,HELD,"留炉另外布点",2,reserve=placements(independent))
    assert not set(placements(independent))&set(placements(additional))
    retest=aggregate(score(data,additional,scale,"留炉另外布点",cache))
    write_csv(HERE/"分型盲测各方法对比.csv",train+test+retest)
    write_csv(HERE/"模板匹配核验.csv",used+held+extra)
    by={(r["批次"],r["信号"],r["分组"],r["方法"]):r for r in test+retest}
    reports=[]
    approved={}
    allgaps=[g for heat in data.values() for g in extract(heat)]
    for key in sorted({stratum(g) for g in allgaps}):
        name=names.get(key,"")
        h=by.get(("留炉盲测",*key,name))
        extra=by.get(("留炉另外布点",*key,name))
        eligible=(h is not None and extra is not None and
                  qualified(h,by.get(("留炉盲测",*key,"时间线性"))) and
                  qualified(extra,by.get(("留炉另外布点",*key,"时间线性"))))
        if eligible:
            approved[key]=h
        candidates=[g for g in allgaps if stratum(g)==key]
        reports.append(dict(信号=key[0],分组=key[1],实际待补区间=len(candidates),实际待补数=sum(g.width for g in candidates),
                            冻结方法=name,盲测炉数=h["炉数"] if h else 0,盲测案例=h["案例数"] if h else 0,
                            盲测达标率=h["达标率"] if h else "",MAE=h["MAE"] if h else "",P90=h["P90"] if h else "",
                            另布点达标率=extra["达标率"] if extra else "",允许回填=int(eligible)))
    write_csv(HERE/"各类缺口回填准入结论.csv",reports)
    repaired=output(data,names,approved,scale,cache)
    print("达标后回填",repaired,"仍空白",4415-repaired,flush=True)


if __name__=="__main__":
    main()

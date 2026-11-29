"""Use two extra holdout placement batches for cumulative oxygen and long CO gaps."""

from itertools import combinations

import numpy as np

import blind_repair as base
from mask_all import CHANNELS, HELD, HERE, SHORT, extract, load_masked, read_csv, write_csv

SEEDS={"补充选型":851023,"补充留炉":675953,"补充复测":805293}


def cadence(y,l,r):
    use=np.r_[np.arange(max(l-38,1),l+1),np.arange(r+1,min(r+39,len(y)))]
    visible=np.isfinite(y[use])&np.isfinite(y[use-1])
    use=use[visible]
    d=y[use]-y[use-1]
    positive=d[d>0]
    if len(positive)<5:
        return None
    level=np.median(positive)
    events=d>.40*level
    best=None
    for period in (2,3,4):
        phases=use%period
        rate=np.array([(events[phases==j].sum()+1.5)/((phases==j).sum()+3) for j in range(period)])
        # Regular repeated observations should expose a reliable discrete update phase.
        strength=float(max(rate)-min(rate))
        if best is None or strength>best[0]:
            best=(strength,period,rate,level)
    return best


def oxygen_discrete(y,t,l,r,stats):
    if stats is None:
        return None,None
    _,period,rate,step=stats
    total=y[r]-y[l]
    count=round(total/step)
    idx=np.arange(l+1,r+1)
    if total==0:
        return np.full(len(t),y[l]),np.full(len(t),y[l])
    if not 1<=count<=len(idx) or len(idx)>14 or abs(total-count*step)>.52*step:
        return None,None
    # Enumerate admissible update sets conditional on both endpoint readings.
    possible=np.array(list(combinations(range(len(idx)),count)),dtype=int)
    p=np.clip(rate[idx%period],.06,.94)
    weights=np.prod((p/(1-p))[possible],axis=1)
    weights/=weights.sum()
    jumps=(idx[possible][:,:,None]<=t[None,None,:]).sum(axis=1)
    expected=weights@jumps
    middle=np.array([np.searchsorted(np.cumsum(np.bincount(jumps[:,k],weights,minlength=count+1)),.5)
                     for k in range(len(t))])
    return y[l]+expected*total/count,y[l]+middle*total/count


def subgroup(matrix,a,b,c,tag):
    anchors=base.safe_anchors(matrix,a,b,c)
    if anchors is None:
        return "无双锚"
    ix,l,r=anchors
    y=matrix[:,c]
    if c==0:
        period=cadence(y,l,r)
        rhythm=("节律明显" if period is not None and period[0]>=.50 else "节律不稳")
        return tag+"·"+rhythm
    left=y[ix[ix<=l][-8:]]
    right=y[ix[ix>=r][:8]]
    magnitude=(abs(y[l])+abs(y[r]))*.5
    quiet=(max(np.ptp(left),np.ptp(right))<=max(.50,.018*magnitude)
           and abs(y[r]-y[l])<=max(1.,.032*magnitude))
    return ("31至45行" if b-a<=45 else "46行及以上")+("·平缓" if quiet else "·变化")


def suggestions(matrix,a,b,c,scale,code,cache,data):
    pred=base.predictors(matrix,a,b,c,scale,code,cache,data)
    known=base.safe_anchors(matrix,a,b,c)
    if known is None:
        return pred
    ix,l,r=known
    y=matrix[:,c]
    t=np.arange(a,b)
    if c==0:
        mean,median=oxygen_discrete(y,t,l,r,cadence(y,l,r))
        if mean is not None:
            pred["条件计量节律平均"]=mean
            pred["条件计量节律中位"]=median
        return pred
    base_line=pred["时间线性"]
    left=y[ix[ix<=l][-8:]]
    right=y[ix[ix>=r][:8]]
    # Downweight very local endpoint levels when a full flat window is available.
    rate=(t-l)/(r-l)
    bridge=(1-rate)*np.median(left)+rate*np.median(right)
    pred["双侧稳健平稳桥"]=.5*base_line+.5*bridge
    pred["局部预测收缩"]=.6*base_line+.4*pred["稳健局部二次"]
    return pred


def rows(data,plan,scale,stage,cache):
    out=[]
    for idx,g,h,a,l,r in plan:
        c=g.channel
        b=a+g.width
        obj=data[h]
        visible=base.hide_template(obj,g,a)
        category=subgroup(visible,a,b,c,g.tag)
        selected=obj.reference[a:b,c]
        truth=obj.raw[a:b,c][selected]
        limits=base.tolerances(truth,c,scale)
        for name,pred in suggestions(visible,a,b,c,scale,h,cache,data).items():
            error=abs(pred[selected]-truth)
            out.append(dict(批次=stage,试验炉=h,信号=CHANNELS[c],分组=category,方法=name,评分点=len(truth),
                            达标点=int((error<=limits).sum()),误差向量=error))
    return out


def used(plan):
    return base.placements(plan)


def main():
    data=load_masked()
    scale=base.estimate_scale(data)
    base.SEEDS.update(SEEDS)
    template=[g for h in data for g in extract(data[h]) if g.channel==0 or (g.channel==2 and g.width>=31)]
    train,which=base.design(data,SHORT,"补充选型",4,template)
    cache={}
    trained=base.aggregate(rows(data,train,scale,"补充选型",cache))
    frozen=base.select(trained)
    write_csv(HERE/"补充分型选型冻结.csv",list(frozen.values()))
    print("定向冻结",[(k,v["方法"]) for k,v in frozen.items()],flush=True)
    prior1,_=base.design(data,HELD,"留炉盲测",4)
    prior2,_=base.design(data,HELD,"留炉另外布点",2,reserve=used(prior1))
    block=used(prior1)+used(prior2)
    hold,first=base.design(data,HELD,"补充留炉",5,template,reserve=block)
    test=base.aggregate(rows(data,hold,scale,"补充留炉",cache))
    extra,second=base.design(data,HELD,"补充复测",4,template,reserve=block+used(hold))
    repeat=base.aggregate(rows(data,extra,scale,"补充复测",cache))
    assert not set(used(hold))&set(used(extra))
    assert not (set(used(hold))|set(used(extra)))&set(block)
    write_csv(HERE/"补充分型与各方法盲测.csv",trained+test+repeat)
    write_csv(HERE/"补充试验形状匹配.csv",which+first+second)
    index={(r["批次"],r["信号"],r["分组"],r["方法"]):r for r in test+repeat}
    approve={}
    notes=[]
    actual={}
    for g in template:
        key=(CHANNELS[g.channel],subgroup(data[g.heat].used,g.first,g.stop,g.channel,g.tag))
        actual.setdefault(key,[]).append(g)
    for key,gaps in sorted(actual.items()):
        name=frozen.get(key,{}).get("方法","")
        a=index.get(("补充留炉",*key,name))
        b=index.get(("补充复测",*key,name))
        ok=(a is not None and b is not None
            and base.qualified(a,index.get(("补充留炉",*key,"时间线性")))
            and base.qualified(b,index.get(("补充复测",*key,"时间线性"))))
        if ok:
            approve[key]=a
        notes.append(dict(信号=key[0],细分=key[1],缺口数=len(gaps),读数=sum(g.width for g in gaps),
                          冻结方法=name,留炉炉数=a["炉数"] if a else 0,留炉案例=a["案例数"] if a else 0,
                          留炉评分点=a["评分点"] if a else 0,留炉达标率=a["达标率"] if a else "",
                          留炉P90=a["P90"] if a else "",复测案例=b["案例数"] if b else 0,
                          复测达标率=b["达标率"] if b else "",可回填=int(ok)))
    write_csv(HERE/"补充分型准入结论.csv",notes)
    primary=read_csv(HERE/"各类缺口回填准入结论.csv")
    names={(r["信号"],r["分组"]):r["冻结方法"] for r in primary}
    approved={(r["信号"],r["分组"]):dict(达标率=float(r["盲测达标率"])) for r in primary if r["允许回填"]=="1"}

    def retest_rule(g,matrix):
        c=g.channel
        key=(CHANNELS[c],subgroup(matrix,g.first,g.stop,c,g.tag))
        if key not in approve:
            return None,"",""
        method=approve[key]["方法"]
        prediction=suggestions(matrix,g.first,g.stop,c,scale,g.heat,cache,data).get(method)
        return prediction,method,approve[key]["达标率"]

    repaired=base.output(data,names,approved,scale,cache,additional=retest_rule)
    print("回填合计",repaired,"空白",4415-repaired,flush=True)


if __name__=="__main__":
    main()

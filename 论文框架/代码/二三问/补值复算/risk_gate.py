"""Check uncertainty before applying more repairs to previously unqualified groups."""

from collections import defaultdict
import json

import numpy as np

import blind_repair as base
import targeted_repair as directed
from mask_all import CHANNELS, HELD, HERE, SHORT, extract, load_masked, read_csv, write_csv

SEEDS={"风险门控选型":670851,"风险门控留炉":771631,"风险门控复测":209671}
LEVELS=(.35,.50,.70,.90,1.20,1.60,2.20,3.0)
POOL=("时间线性","稳健局部二次","局部趋势卡尔曼","跨信号岭回归","稳健局部直线",
      "氧量进度线性","双侧稳健平稳桥","条件计量节律平均","端点均值","多法中位数","低分歧组合")


def bucket(g):
    return CHANNELS[g.channel], g.tag if g.channel==0 else "31至45行" if g.width<=45 else "46行及以上"


def measures(g,matrix,a,b,scale,h,cache,data):
    preds=directed.suggestions(matrix,a,b,g.channel,scale,h,cache,data)
    if not preds:
        return None,{}
    c=g.channel
    ix,l,r=base.safe_anchors(matrix,a,b,c)
    y=matrix[:,c]
    # Spread and side roughness use visible measurements only.
    reference=[preds[name] for name in ("时间线性","局部趋势卡尔曼","稳健局部二次","氧量进度线性")
               if name in preds]
    reference=np.array(reference)
    mid=np.median(reference,axis=0)
    lo,hi=y[l],y[r]
    tolerance=float(base.tolerances(np.array([(lo+hi)*.5]),c,scale)[0])
    spread=float(np.quantile(np.ptp(reference,axis=0),.80))
    t=(np.arange(a,b)-l)/(r-l)
    slopes=[]
    for flank in (ix[ix<=l][-8:],ix[ix>=r][:8]):
        v=y[flank]
        slopes.extend(abs(np.diff(v))/np.maximum(np.diff(flank),1))
    local=float(np.median(slopes))
    score=(.65*spread+.18*abs(hi-lo)+.55*local)/tolerance
    # Shrink competing shapes toward the interpolation line when they disagree.
    predicted=preds["时间线性"]
    blend=.68*predicted+.32*mid if score>.9 else .35*predicted+.65*mid
    if c==0:
        clock=preds.get("条件计量节律平均",mid)
        blend=.7*clock+.3*(lo+(hi-lo)*t)
        blend=np.maximum.accumulate(np.clip(blend,lo,hi))
    preds["低分歧组合"]=blend
    return score,preds


def generate(data,plan,scale,cache,which):
    output=[]
    for idx,g,h,a,_,_ in plan:
        b=a+g.width
        obj=data[h]
        x=base.hide_template(obj,g,a)
        ref=obj.reference[a:b,g.channel]
        truth=obj.raw[a:b,g.channel][ref]
        small=base.tolerances(truth,g.channel,scale)
        risk,preds=measures(g,x,a,b,scale,h,cache,data)
        if risk is not None:
            errors={m:abs(val[ref]-truth) for m,val in preds.items() if m in POOL}
            output.append((bucket(g),h,risk,small,errors))
    print(which,len(output),flush=True)
    return output


def stats(records,method,limit):
    samples=[(heat,error[method],tol) for _,heat,score,tol,error in records if method in error and score<=limit]
    if not samples:
        return dict(炉数=0,盲测段=0,评分点=0,达标点=0,达标率=0.,MAE=0.)
    hits=sum(int((error<=tol).sum()) for _,error,tol in samples)
    errors=np.concatenate([error for _,error,tol in samples])
    return dict(炉数=len({h for h,_,_ in samples}),盲测段=len(samples),评分点=len(errors),达标点=hits,
                达标率=hits/len(errors),MAE=float(errors.mean()))


def select(train,actual):
    selected={}
    for key,risks in actual.items():
        group=[r for r in train if r[0]==key]
        options=[]
        for method in POOL:
            for limit in LEVELS:
                usable=sum(n for risk,n in risks if risk is not None and risk<=limit)
                if not usable:
                    continue
                result=stats(group,method,limit)
                if result["达标率"]>=.92 and result["盲测段"]>=20 and result["炉数"]>=3:
                    options.append(dict(方法=method,风险上限=limit,实际可试点=usable,**result))
        if options:
            selected[key]=max(options,key=lambda r:(r["实际可试点"],r["达标率"],-r["MAE"]))
    return selected


def main():
    data=load_masked()
    scale=base.estimate_scale(data)
    cache={}
    base.SEEDS.update(directed.SEEDS)
    base.SEEDS.update(SEEDS)
    first=read_csv(HERE/"各类缺口回填准入结论.csv")
    names={(r["信号"],r["分组"]):r["冻结方法"] for r in first}
    approved={(r["信号"],r["分组"]):dict(达标率=float(r["盲测达标率"])) for r in first if r["允许回填"]=="1"}
    second={(r["信号"],r["细分"]):(r["冻结方法"],float(r["留炉达标率"])) for r in
            read_csv(HERE/"补充分型准入结论.csv") if r["可回填"]=="1"}
    every=[g for h in data for g in extract(data[h])]
    target=[g for g in every if base.stratum(g) not in approved and
            (CHANNELS[g.channel],directed.subgroup(data[g.heat].used,g.first,g.stop,g.channel,g.tag)) not in second]
    risks=defaultdict(list)
    for g in target:
        score,_=measures(g,data[g.heat].used,g.first,g.stop,scale,g.heat,cache,data)
        risks[bucket(g)].append((score,g.width))
    train_plan,_=base.design(data,SHORT,"风险门控选型",5,target)
    train=generate(data,train_plan,scale,cache,"选型")
    choices=select(train,risks)
    (HERE/"风险门控冻结.json").write_text(json.dumps([dict(信号=k[0],长度=k[1],**v) for k,v in choices.items()],
                                          ensure_ascii=False,indent=2),encoding="utf-8")
    print("门控冻结",choices,flush=True)
    dry1,_=base.design(data,HELD,"留炉盲测",4)
    dry2,_=base.design(data,HELD,"留炉另外布点",2,reserve=directed.used(dry1))
    excluded=directed.used(dry1)+directed.used(dry2)
    targeted=[g for g in every if g.channel==0 or (g.channel==2 and g.width>=31)]
    earlier1,_=base.design(data,HELD,"补充留炉",5,targeted,reserve=excluded)
    earlier2,_=base.design(data,HELD,"补充复测",4,targeted,reserve=excluded+directed.used(earlier1))
    excluded+=directed.used(earlier1)+directed.used(earlier2)
    hold,_=base.design(data,HELD,"风险门控留炉",6,target,reserve=excluded)
    repeat,_=base.design(data,HELD,"风险门控复测",5,target,reserve=excluded+directed.used(hold))
    assert not set(directed.used(hold))&set(directed.used(repeat))
    test=generate(data,hold,scale,cache,"留炉")
    retest=generate(data,repeat,scale,cache,"复测")
    passed={}
    report=[]
    for key in sorted(risks):
        choice=choices.get(key)
        actual=sum(n for _,n in risks[key])
        if choice is None:
            report.append(dict(信号=key[0],分组=key[1],待补数=actual,冻结方法="",可试点=0,
                               留炉段=0,留炉达标率="",复测段=0,复测达标率="",通过=0))
            continue
        method,limit=choice["方法"],choice["风险上限"]
        a=stats([r for r in test if r[0]==key],method,limit)
        b=stats([r for r in retest if r[0]==key],method,limit)
        ok=all(r["盲测段"]>=12 and r["炉数"]>=3 and r["达标率"]>=.90 for r in (a,b))
        if ok:
            passed[key]=(method,limit,a["达标率"])
        report.append(dict(信号=key[0],分组=key[1],待补数=actual,冻结方法=method,可试点=choice["实际可试点"],
                           留炉段=a["盲测段"],留炉达标率=a["达标率"],复测段=b["盲测段"],复测达标率=b["达标率"],通过=int(ok)))
    write_csv(HERE/"风险门控回填核验.csv",report)

    def final_rule(g,matrix):
        a,b,c=g.first,g.stop,g.channel
        earlier=(CHANNELS[c],directed.subgroup(matrix,a,b,c,g.tag))
        if earlier in second:
            name,rate=second[earlier]
            value=directed.suggestions(matrix,a,b,c,scale,g.heat,cache,data).get(name)
            return value,name,rate
        candidate=passed.get(bucket(g))
        if candidate is None:
            return None,"",""
        name,limit,rate=candidate
        score,options=measures(g,matrix,a,b,scale,g.heat,cache,data)
        if score is not None and score<=limit:
            return options.get(name),name,rate
        return None,"",""

    fixed=base.output(data,names,approved,scale,cache,additional=final_rule)
    print("经三轮条件核验回填",fixed,"保留空白",4415-fixed,flush=True)


if __name__=="__main__":
    main()

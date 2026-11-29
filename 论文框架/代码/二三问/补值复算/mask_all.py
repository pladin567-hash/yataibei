"""Freeze all flagged observations as missing while retaining original readouts."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HOME_DIR=Path(__file__).resolve().parent
HERE=HOME_DIR/"复算输出"
POINTS=HOME_DIR.parent/"数据"/"十炉筛查与复核逐点.csv"
CHANNELS=("累计氧量","CO2","CO")
SHORT=("6B03205","6B03270","6C02057","6C02059","6C02107")
HELD=("6B03206","6B03271","6C02058","6C02060","6C02108")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as output:
        writer=csv.DictWriter(output,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

ARTIFACT=HERE/"十炉全疑点遮蔽数据.csv"
SEAL=HERE/"遮蔽与盲测分组.json"
SIZES=(("1行",1),("2至4行",4),("5至12行",12),("13至30行",30),("31至65行",65),("66行及以上",100000))


@dataclass(frozen=True)
class Heat:
    code: str
    raw: np.ndarray
    used: np.ndarray
    masked: np.ndarray
    reference: np.ndarray


@dataclass(frozen=True)
class Gap:
    heat: str
    channel: int
    first: int
    stop: int
    geometry: np.ndarray

    @property
    def width(self):
        return self.stop-self.first

    @property
    def tag(self):
        return next(label for label,upper in SIZES if self.width<=upper)


def ranges(flags):
    index=np.flatnonzero(np.diff(np.r_[False,flags,False]))
    return zip(index[::2],index[1::2])


def extract(heat):
    for c in range(len(CHANNELS)):
        for a,b in ranges(heat.masked[:,c]):
            yield Gap(heat.code,c,int(a),int(b),heat.masked[a:b].copy())


def materialize():
    HERE.mkdir(exist_ok=True)
    upstream=json.loads((POINTS.parent/"筛查结果冻结.json").read_text(encoding="utf-8"))
    assert upstream["记录散列"]==digest(POINTS)
    output=[]
    counts=Counter()
    for row in read_csv(POINTS):
        record={k:row[k] for k in ("炉次","采样行","标称时间秒")}
        for ch in CHANNELS:
            raw=row[ch+"_原值"]
            flag=row[ch+"_筛查标记"]
            historic=row[ch+"_历史形态旁证"]
            masked=bool(flag!="均未标记" or historic or row[ch+"_暂时屏蔽"]=="1")
            assert not masked or row[ch+"_保守参考资格"]=="0"
            record.update({ch+"_原值":raw,ch+"_遮蔽后":"" if masked else raw,ch+"_遮蔽":int(masked),
                           ch+"_筛查标记":flag,ch+"_形态旁证":historic,ch+"_保守参考":row[ch+"_保守参考资格"]})
            counts[ch]+=int(masked)
        output.append(record)
    assert len(output)==13589 and counts==dict(zip(CHANNELS,(153,700,3562)))
    write_csv(ARTIFACT,output)
    SEAL.write_text(json.dumps(dict(遮蔽读数=sum(counts.values()),可见读数=40767-sum(counts.values()),
                    各列=dict(counts),选型炉=SHORT,留炉=HELD,遮蔽表SHA256=digest(ARTIFACT)),ensure_ascii=False,indent=2),encoding="utf-8")
    data=load_masked()
    out=[]
    for h,obj in data.items():
        for gap in extract(obj):
            out.append(dict(炉次=h,信号=CHANNELS[gap.channel],首行=gap.first+1,末行=gap.stop,行数=gap.width,
                            长度组=gap.tag,伴随遮蔽读数=int(gap.geometry.sum()-gap.width),
                            炉段比例=(gap.first+gap.stop)/2/len(obj.raw)))
    assert len(out)==517
    write_csv(HERE/"实际缺口模板517段.csv",out)


def load_masked():
    seal=json.loads(SEAL.read_text(encoding="utf-8"))
    assert digest(ARTIFACT)==seal["遮蔽表SHA256"]
    groups=defaultdict(list)
    for row in read_csv(ARTIFACT):
        groups[row["炉次"]].append(row)
    data={}
    for h,rows in groups.items():
        raw=np.array([[float(r[ch+"_原值"]) for ch in CHANNELS] for r in rows])
        used=np.array([[float(r[ch+"_遮蔽后"] or "nan") for ch in CHANNELS] for r in rows])
        mask=np.array([[r[ch+"_遮蔽"]=="1" for ch in CHANNELS] for r in rows])
        ref=np.array([[r[ch+"_保守参考"]=="1" for ch in CHANNELS] for r in rows])
        assert np.array_equal(np.isnan(used),mask)
        assert np.array_equal(used[~mask],raw[~mask]) and not (mask&ref).any()
        data[h]=Heat(h,raw,used,mask,ref)
    assert sum(int(x.masked.sum()) for x in data.values())==4415
    assert sum(int(x.reference.sum()) for x in data.values())==22411
    return data


if __name__=="__main__":
    materialize()

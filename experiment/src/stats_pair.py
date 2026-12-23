"""Парная точность и ровно одно первичное сравнение."""
import re

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ARMS = ["A","E","C","W"] + [f"{k}{s}" for s in (17,43,101) for k in "GFS"]


def extract(answers):
    values = []
    for item in answers:
        group = [item] if isinstance(item,str) else item
        assert len(group)==1
        match = re.fullmatch(r"(?:label\s*:\s*)?(\d+)", str(group[0]).strip(), re.I)
        assert match
        values.append(int(match[1]))
    assert len(values)==100
    return values


def contrasts(frame):
    rows = []
    for s in (17,43,101):
        learner = f"G{s}"
        g = frame[learner]
        for k in ("E", f"F{s}", f"S{s}", "A", "W", "C"):
            ref = frame[k]
            more = int(((g==frame.y) & (ref!=frame.y)).sum())
            less = int(((g!=frame.y) & (ref==frame.y)).sum())
            swap = int((g!=ref).sum())-more-less
            rows.append(dict(G=learner, ref=k, n=len(frame), hits_G=int((g==frame.y).sum()),
                             hits_ref=int((ref==frame.y).sum()), wins=more, losses=less, swap=swap,
                             pp=100*(more-less)/len(frame)))
    return pd.DataFrame(rows)


def decision(frame):
    row = contrasts(frame).iloc[0].to_dict()
    assert row["G"]=="G17" and row["ref"]=="E"
    b,c,n = row["wins"],row["losses"],len(frame)
    p = float(binomtest(b,b+c).pvalue) if b+c else 1.
    # Два точных интервала по 97,5% дают совместное покрытие не ниже 95%.
    w,l = [binomtest(v,n).proportion_ci(.975,method="exact") for v in (b,c)]
    verdict = "superior" if b>c and p<.05 else "not_confirmed"
    return dict(**row,p=p,lo=100*(w.low-l.high),hi=100*(w.high-l.low),verdict=verdict)


def table(frame):
    rows=[]
    for key in ARMS:
        y, p = frame.y, frame[key]
        f1 = [2*((y==k)&(p==k)).sum()/((p==k).sum()+(y==k).sum()) for k in np.union1d(y,p)]
        rows.append(dict(method=key, n=len(y), correct=int((y==p).sum()),
                         pct=100*(y==p).mean(), macro_f1=np.mean(f1)))
    return pd.DataFrame(rows)


def checks():
    frame = pd.DataFrame({k:[0]*6+[1]*4 for k in ARMS}).assign(G17=1,y=1)
    assert decision(frame)["p"]==.03125 and decision(frame)["verdict"]=="superior"
    assert decision(frame.iloc[1:])["p"]==.0625 and decision(frame.iloc[6:])["p"]==1
    assert decision(frame.assign(y=2))["swap"]==6
    assert decision(frame.assign(y=0))["verdict"]=="not_confirmed"
    assert extract([["label: 6"],"0"]*50)==[6,0]*50

"""Независимая сверка по сохранённым строкам. Только стандартная библиотека."""
import csv
import hashlib
import json
import math
from collections import Counter
from math import isclose
from zipfile import Path as ZipPath
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ZipPath(ROOT/"results.zip")
V = DATA/"verified"
ARCHIVE = "f644ae0b17e2c0694cbe8b3cbce4cfe6c523bcbdd23057cb5076084f49b43ce5"
SEAL = "d555fc7eaab1728d0371fd906c466091f94593247e8556f115bb6ecd58912679"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name, folder=V):
    with (folder/name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def chain():
    assert digest(ROOT/"results.zip")==ARCHIVE
    prev, last = None, ""
    for stage in ("history","blind","score"):
        path = V/(stage+".lock")
        data = json.loads(path.read_text())
        assert data["stage"]==stage and data["previous"]==prev and data["utc"]>last
        assert not data.get("fixture")
        for name, checksum in data["code"].items():
            root = DATA if name=="protocol.md" else ROOT
            assert digest(root/name)==checksum, name
        for k,v in data["files"].items():
            if k.startswith("results/"):
                assert digest(V/Path(k).name)==v, k
        assert ("data/queries.json" in data["files"]) == (stage!="history")
        assert ("data/key.json" in data["files"]) == (stage=="score")
        if stage!="history":
            assert (V/(stage+".start")).read_text()==prev
        prev, last = digest(path), data["utc"]
    assert prev==SEAL


def compare(rows, g, ref):
    status = Counter((r[g]==r["y"],r[ref]==r["y"]) for r in rows)
    w,l = status[True,False],status[False,True]
    both = status[True,True]
    swap = sum(r[g]!=r[ref] for r in rows)-w-l
    return dict(n=len(rows), hits_G=both+w, hits_ref=both+l, wins=w, losses=l, swap=swap)


def match(rows, table):
    for r in table:
        values = compare(rows,r["G"],r["ref"])
        assert all(int(r[k])==v for k,v in values.items())
        delta = 100*(values["wins"]-values["losses"])/len(rows)
        assert math.isclose(float(r["pp"]),delta,abs_tol=1e-10)


def verify():
    chain()
    pred, scored = read("predictions.csv"), read("scored.csv")
    assert len(pred)==len(scored)==100
    for i,(before,after) in enumerate(zip(pred,scored),1):
        assert "y" not in before and before["i"]==str(i)
        assert before=={k:v for k,v in after.items() if k!="y"}
    history=read("history.csv")
    assert [int(r["index"]) for r in history] == list(range(317,8296))
    assert all(r["E"]==r[f"G{s}"]==r[f"S{s}"] for s in (17,43,101)
               for r in history if int(r["block"])==2)
    assert all(r[f"G{s}"]==r[f"F{s}"] for s in (17,43,101)
               for r in history if int(r["block"])<=14)
    late = [r for r in history if int(r["block"])>=14]
    match(late,read("late_pairs.csv"))
    match(scored,read("pairs.csv"))
    match([r for r in scored if r["duplicate"]=="False"],read("noncopies.csv"))
    for table,rows in [("late.csv",late), ("scores.csv",scored)]:
        for r in read(table):
            assert int(r["correct"])==sum(t[r["method"]]==t["y"] for t in rows)
    result = json.loads((V/"decision.json").read_text())
    stats = compare(scored,"G17","E")
    assert all(result[k]==v for k,v in stats.items())
    b,c = stats["wins"],stats["losses"]
    p = min(1.,2*sum(math.comb(b+c,i) for i in range(min(b,c)+1))/2**(b+c))
    assert result["p"]==p and (result["verdict"]=="superior")==bool(p<.05 and b>c)
    return dict(**stats,p=p,verdict=result["verdict"])


def concentration():
    rows = read("scored.csv")
    keys = set(r["y"] for r in rows)
    wins = Counter(r["y"] for r in rows if r["G17"]==r["y"]!=r["E"])
    keep = [compare([r for r in rows if r["y"]!=k],"G17","E") for k in keys]
    values = [100*(r["wins"]-r["losses"])/r["n"] for r in keep]
    return dict(labels=len(keys),win_labels=len(wins),max_wins=max(wins.values()),
                min_pp=min(values),max_pp=max(values))


def cases(folder, table):
    for case in json.loads((folder/"cases.json").read_text()):
        orig=table[case["row"]]
        assert all(int(orig[k])==case[k] for k in ("block","y","G","E","rank","held","drop"))
        for code,rec in case.items():
            if not code.isdigit():
                continue
            for arm in ("E","G"):
                scores=rec["top_"+arm.lower()]
                assert all(i < case["row"] for i,_,v in scores)
                v=sum(s[2] for s in scores[:3])/3
                assert isclose(v,rec[arm],abs_tol=1e-6)
            assert isclose(sum(rec["held_scores"])/3,rec["held"],abs_tol=1e-6)
            if int(code)==case["E"]:
                assert isclose(sum(s[2] for s in rec["top_e"][1:])/3,rec["drop"],abs_tol=1e-6)


def check(folder=DATA/"diagnostics"):
    source=read("history.csv")
    rows={int(r["row"]):r for r in read("audit.csv",folder)}
    assert len(rows)==4222
    for old in source:
        if int(old["block"])<14:
            continue
        new=rows[int(old["index"])+1]
        assert old["G17"]==new["G"] and all(old[k]==new[k] for k in ("E","block","y"))
    errors=[r for r in rows.values() if r["E"]!=r["y"]]
    wins=[r for r in errors if r["G"]==r["y"]]
    losses=[r for r in rows.values() if r["E"]==r["y"]!=r["G"]]
    res = dict(errors=len(errors),wins=len(wins),losses=len(losses),
               recover_by_drop=sum(r["drop"]==r["y"] for r in errors),
               same_sufficient=sum(r["held"]==r["y"] for r in wins),
               changed_needed=sum(r["held"]!=r["y"] for r in wins))
    counts=json.loads((folder/"counts.json").read_text())
    assert all(counts[k]==v for k,v in res.items())
    unique=read("unique.csv",folder)
    assert {int(r["row"]) for r in unique}==rows.keys() and len(unique)==len(rows)
    changes=json.loads((folder/"unique_counts.json").read_text())
    for name in "EG":
        pairs=[(rows[int(r["row"])],r) for r in unique]
        corrected=sum(a[name]!=a["y"]==u[name+"new"] for a,u in pairs)
        lost=sum(a[name]==a["y"]!=u[name+"new"] for a,u in pairs)
        assert (corrected,lost)==(changes[name]["wins"],changes[name]["losses"])
    for filename in ("plan.md","duplicate_plan.md"):
        assert hashlib.sha256((folder/filename).read_bytes()).hexdigest() in (folder/"stamp.txt").read_text()
    cases(folder, rows)
    return res



def test_primary():
    result = verify()
    assert (result["hits_G"],result["hits_ref"]) == (77,62)
    assert (result["wins"],result["losses"],result["swap"]) == (16,1,10)
    assert result["p"] == 0.000274658203125


def test_history():
    result = check()
    assert result["errors"]==1038 and result["recover_by_drop"]==210
    assert result["same_sufficient"]+result["changed_needed"]==result["wins"]==499


def test_pairs():
    rows=[{"E":1,"G":0,"y":0},{"E":2,"G":3,"y":1},{"E":0,"G":1,"y":0}]
    assert compare(rows,"G","E")==dict(n=3,hits_G=1,hits_ref=1,wins=1,losses=1,swap=1)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Проверка требует Python без флага -O")
    test_primary()
    test_history()
    test_pairs()
    print("OK: 77/100 vs 62/100, 16 wins, 1 loss, 10 wrong swaps. History and paired counts verified.")

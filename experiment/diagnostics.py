"""Режимы ноутбука и поздняя диагностика. Пересчёт истории по флагу --history."""
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from test_nlu import DATA, ROOT, chain, check


def reproduce(mode, model):
    """В отдельной папке восстанавливаем точную структуру зафиксированных исходников."""
    chain()
    work = Path(mkdtemp(prefix="nlu-"))
    source = work/"method"
    shutil.copytree(ROOT/"src",source/"src",ignore=shutil.ignore_patterns("__pycache__"))
    for filename in ("run.py","requirements.txt"):
        shutil.copyfile(ROOT/filename,source/filename)
    (source/"protocol.md").write_bytes((DATA/"protocol.md").read_bytes())
    env = dict(os.environ, CPU=sys.executable, MODEL=str(Path(model).expanduser().resolve()),
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONPATH=str(source/"src"), PYTHONDONTWRITEBYTECODE="1",
               CUBLAS_WORKSPACE_CONFIG=":4096:8")
    if env.get("MAB_DATA"):
        env["MAB_DATA"]=str(Path(env["MAB_DATA"]).expanduser().resolve())

    def step(*args):
        subprocess.run([sys.executable,str(source/"run.py"),*args],cwd=work,env=env,check=True)

    def seal(stage):
        return hashlib.sha256((work/"results"/(stage+".lock")).read_bytes()).hexdigest()

    if mode=="rehearsal":
        step("rehearsal")
    elif mode=="history":
        step("history")
        diagnose(work,env)
    elif mode=="full":
        step("history")
        step("blind",seal("history"))
        step("score",seal("blind"))
    else:
        raise ValueError(mode)
    return work/"results"


def diagnose(work, env):
    folder=work/"diagnostics"
    (folder/"cache").mkdir(parents=True)
    for stage, python in [("--gpu",env["GPU"]),("--summaries",sys.executable)]:
        subprocess.run([python,str(Path(__file__).resolve()),stage],cwd=folder,env=env,check=True)
    original=DATA/"diagnostics"
    for name in ("plan.md","duplicate_plan.md","stamp.txt"):
        (folder/name).write_bytes((original/name).read_bytes())
    print(check(folder))
    for name in ("counts.json","cases.json","audit.csv","unique.csv","unique_counts.json","counts_by_block.csv"):
        assert (original/name).read_bytes()==(folder/name).read_bytes(), name
    print("Шесть диагностических результатов совпали с архивом")


def history():
    blocks, y = np.loadtxt("../data/feedback.csv", delimiter=",", dtype=int, skiprows=1).T
    x = torch.from_numpy(np.load("../data/x.npy")).cuda()
    with open("../results/history.csv") as f:
        data = list(csv.DictReader(f))
    pred = np.array([[int(r[k]) for k in ("index","block","y","E","G17")] for r in data])
    steps = [json.loads(r) for r in Path("../results/trail.jsonl").read_text().splitlines()]
    assert len(steps)==26
    return blocks, y, x, pred, steps


def neighbors(x, n, reader):
    sim = fn.normalize(x[n:]) @ fn.normalize(x[:n]).T
    scores = reader.scores(x[n:], x[:n])
    pad = fn.pad(sim, (0,1), value=-torch.inf)
    top = pad[:,reader.index].topk(4,dim=2)
    code = torch.arange(len(reader.codes),device=x.device)
    idx = reader.index[code[None,:,None],top.indices]
    return sim, scores, top.values, idx


def inspect(x, n, layer, reader, b):
    assert torch.all((reader.index < n).sum(1)>=4)
    sim, e, evals, eidx = neighbors(x,n,reader)
    gsim, g, gvals, gidx = neighbors(layer(x),n,reader)
    row = torch.arange(len(e),device=x.device)
    same_vals = gsim[row[:,None,None],eidx[:,:,:3]]
    frozen = same_vals.mean(-1)
    drop = e.clone()
    a = e.argmax(1)
    drop[row,a] = evals[row,a,1:4].mean(-1)
    out = dict(E=e,G=g,held=frozen,drop=drop,evals=evals,gvals=gvals,eidx=eidx,gidx=gidx,
               same_vals=same_vals,nearest=sim.argmax(1),codes=torch.as_tensor(reader.codes,device=x.device))
    np.savez(f"cache/block{b}.npz", **{k:v.cpu().numpy() for k,v in out.items()})


def replay():
    torch.use_deterministic_algorithms(True)
    blocks, y, raw, target, steps = history()
    n = int((blocks==1).sum())
    first = raw[:n].mean(0)
    run = Run(raw.size(1),17,raw.device)
    start = n
    chunks=[]
    texts=[json.loads(t) for t in Path("../data/texts.jsonl").read_text().splitlines()]
    keep=first_copy(y,texts)
    for b in range(2,28):
        end = n + int((blocks==b).sum())
        x = raw[:end]-first
        r = Reader(y[:n], raw.device)
        e = r.predict(x,n)
        g = r.predict(x,n,run.g)
        if b>=14:
            with torch.no_grad():
                inspect(x,n,run.g,r,b)
                chunks.append(evaluate(b,x,n,r,run,keep,texts))
        gold = y[n:end]
        result = np.column_stack((np.arange(n,end),blocks[n:end],gold,e,g))
        np.testing.assert_array_equal(result, target[n-start:end-start])
        ids = np.flatnonzero(np.isin(gold,r.codes))
        run.receive(r,x,n,b,ids,np.searchsorted(r.codes,gold[ids]))
        assert fingerprint(run.g)==steps[b-2]["states"]["17"]["G"]
        n = end
    head="row,Enew,Erep,E28,E47,Gnew,Grep,G28,G47"
    np.savetxt("unique.csv",np.vstack(chunks),delimiter=",",header=head,comments="",
               fmt=["%d","%d","%d","%.8f","%.8f","%d","%d","%.8f","%.8f"])
    print("Matched E and G17 predictions, rows:",n-start,"state digests:",len(steps))


def first_copy(y, texts):
    unique = {}
    keep = [unique.setdefault((int(code),txt),i)==i for i,(code,txt) in enumerate(zip(y,texts))]
    return np.asarray(keep)


def votes(x, reader, n, keep, texts, ids):
    sim = fn.normalize(x[n:]) @ fn.normalize(x[:n]).T
    sim[:,~torch.as_tensor(keep[:n],device=x.device)] = -torch.inf
    pad = fn.pad(sim,(0,1),value=-torch.inf)
    v = pad[:,reader.index].topk(3,dim=2).values
    assert torch.isfinite(v).all()
    scores = v.mean(-1).cpu().numpy()
    label = reader.codes[scores.argmax(1)]
    repeated = [int(len({texts[k] for k in row[:3]})<3) for row in ids]
    return label, repeated, scores[:,reader.codes==28].ravel(), scores[:,reader.codes==47].ravel()


def evaluate(b, x, n, r, run, keep, texts):
    rows = np.arange(n+1,n+1+len(x)-n)
    out = [rows]
    with np.load(f"cache/block{b}.npz") as a:
        for k, z in (("E",x),("G",run.g(x))):
            win=a[k].argmax(1)
            idx=a[k.lower()+"idx"][np.arange(len(rows)),win]
            out.extend(votes(z,r,n,keep,texts,idx))
    return np.column_stack(out)


def records(fb, texts, b):
    ix = fb.index[fb.block==b].to_numpy()
    n = ix.min()
    y = fb.y.values
    with np.load(f"cache/block{b}.npz") as a:
        data = {k:a[k] for k in a}
    codes = data["codes"]
    r = np.arange(len(ix))
    gold = np.searchsorted(codes,y[ix])
    assert np.array_equal(codes[gold], y[ix])
    for k in ("eidx","gidx"):
        ids = data[k]
        assert (ids<n).all() and np.all(y[ids]==codes[None,:,None])
    choice = {k:codes[data[k].argmax(1)] for k in ("E","G","held","drop")}
    df = pd.DataFrame(dict(row=ix+1,block=b,y=y[ix],**choice))
    df["NN"] = y[data["nearest"]]
    df["NNrow"] = data["nearest"]+1
    df["copy"] = pd.Series(texts[ix]).isin(texts[:n])
    df["rank"] = (np.argsort(np.argsort(-data["E"],kind="stable"),kind="stable")[r,gold]+1)
    df["gap"] = data["E"].max(1)-data["E"][r,gold]
    for name in ("E","G"):
        idx = data[name.lower()+"idx"]
        vals = data[name.lower()+"vals"]
        leader = np.searchsorted(codes,choice[name])
        df[name+"row"] = idx[r,leader,0]+1
        df[name+"win"] = data[name][r,leader]
        df[name+"true"] = data[name][r,gold]
        df[name+"top"] = vals[r,leader,0]
    return df


def summarize(d):
    e, g = d.E==d.y, d.G==d.y
    h, nn = d.held==d.y, d.NN==d.y
    rescue = d["drop"]==d.y
    stats = dict(n=len(d), E=e.sum(), G=g.sum(), errors=(~e).sum(), wins=(~e & g).sum(),
                 losses=(e & ~g).sum(), missed=(~e & ~g).sum(), copied=d["copy"].sum(),
                 copied_missed=(~e & d["copy"]).sum(), second=(d["rank"]==2).sum(),
                 second_fixed=((d["rank"]==2)&g).sum(), recover_by_one=(~e & nn).sum(),
                 recover_by_drop=(~e & rescue).sum(), fixed_and_drop=(~e & g & rescue).sum(),
                 held_all=h.sum(),held_win=(~e & h).sum(), held_loss=(e & ~h).sum(),
                 same_sufficient=(~e & g & h).sum(), changed_needed=(~e & g & ~h).sum(),
                 held_still_right=(e & ~g & h).sum(),rise=(~h&g).sum(),fall=(h&~g).sum())
    return {k:int(v) for k,v in stats.items()}


def summarize_history():
    fb = pd.read_csv("../data/feedback.csv")
    texts = np.array([json.loads(t) for t in Path("../data/texts.jsonl").read_text().splitlines()])
    d = pd.concat([records(fb,texts,b) for b in range(14,28)],ignore_index=True)
    orig = pd.read_csv("../results/history.csv").query("block>=14")
    np.testing.assert_array_equal(d[["block","y","E","G"]],orig[["block","y","E","G17"]])
    stats = summarize(d)
    assert (stats["n"],stats["wins"],stats["losses"])==(4222,499,127)
    d.to_csv("audit.csv",index=False)
    Path("counts.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(stats)
    grouped = [dict(block=b,**summarize(rows)) for b,rows in d.groupby("block")]
    pd.DataFrame(grouped).to_csv("counts_by_block.csv",index=False)


def one(row, df, texts):
    item = df.loc[row]
    block = int(item.block)
    j = int(row - df.index[df.block==block].min())
    with np.load(f"cache/block{block}.npz") as a:
        group = {int(item[k]) for k in ("y","G","E","held","drop")}
        results = {key:int(item[key]) for key in ("y","G","E","held","drop","NN","rank")}
        for k in sorted(group):
            col = np.searchsorted(a["codes"], k)
            rec = {mode:float(a[mode][j,col]) for mode in ("E","G","held","drop")}
            for mode in ("e","g"):
                ids = a[mode+"idx"][j,col]
                vals = a[mode+"vals"][j,col]
                rec["top_"+mode]=[[int(i+1),texts[i],float(v)] for i,v in zip(ids,vals)]
            rec["held_scores"]=a["same_vals"][j,col].tolist()
            results[str(k)]=rec
    return dict(row=row,block=block,query=texts[row-1],**results)


def make_cases():
    df=pd.read_csv("audit.csv",index_col="row")
    texts=[json.loads(t) for t in Path("../data/texts.jsonl").read_text().splitlines()]
    rows=[4079,4081,4218,4278]
    cases = [one(i,df,texts) for i in rows]
    Path("cases.json").write_text(json.dumps(cases,ensure_ascii=False,indent=2)+"\n")


def duplicates():
    d=pd.read_csv("audit.csv").merge(pd.read_csv("unique.csv"),on="row",validate="one_to_one")
    assert len(d)==4222
    out={}
    for k in "EG":
        had = d[k]==d.y
        now = d[k+"new"]==d.y
        rep = d[k+"rep"].astype(bool)
        out[k] = dict(hits=int(had.sum()), new=int(now.sum()), wins=int((now&~had).sum()),
                      losses=int((had&~now).sum()), repeat=int(rep.sum()), repeat_wrong=int((rep&~had).sum()),
                      repeat_fixed=int((rep&~had&now).sum()))
    Path("unique_counts.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    if sys.argv[1:]==["--history"]:
        print(reproduce("history",os.environ["MODEL"]))
    elif sys.argv[1:]==["--gpu"]:
        import torch
        import torch.nn.functional as fn
        from pilot import Run, Reader, fingerprint
        replay()
    elif sys.argv[1:]==["--summaries"]:
        import pandas as pd
        summarize_history()
        make_cases()
        duplicates()
    else:
        print("Для пересчёта истории передайте --history")

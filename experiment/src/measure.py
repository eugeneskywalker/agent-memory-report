"""Парные таблицы для истории и однократной сверки с ключом."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import data
from stats_pair import ARMS, checks, contrasts, decision, extract, table

OUT = Path("results")


def history():
    checks()
    fb = pd.read_csv("data/feedback.csv")
    rows = fb[fb.block>1]
    for k in ["data/lexical.csv", OUT/"dense.csv"]:
        arm = pd.read_csv(k, index_col="index")
        pd.testing.assert_series_equal(rows.block, arm.block, check_names=False)
        rows = rows.join(arm.drop(columns="block"))
    assert not rows.isna().any().any()
    trace = [json.loads(t) for t in (OUT/"trail.jsonl").read_text().splitlines()]
    for seed in (17,43,101):
        s=str(seed)
        fixed={v["states"][s]["F"] for v in trace if v["block"]>=13}
        assert fixed=={trace[11]["states"][s]["G"]}
        assert (rows.loc[rows.block<=14,"G"+s]==rows.loc[rows.block<=14,"F"+s]).all()
        with np.load(OUT/"weights.npz") as saved:
            for key in "GFS":
                assert np.isfinite(saved[key+s+"_u"]).all()
    rows.to_csv(OUT/"history.csv", index_label="index")
    tail = rows[rows.block>=14]
    table(tail).to_csv(OUT/"late.csv",index=False)
    contrasts(tail).to_csv(OUT/"late_pairs.csv",index=False)
    result = [contrasts(d).assign(block=b) for b,d in rows.groupby("block")]
    pd.concat(result).to_csv(OUT/"blocks.csv",index=False)
    print("history:",len(rows), "late:",len(tail), "frozen states: OK")


def blind():
    frame = pd.read_csv(OUT/"predictions.csv")
    assert frame.i.tolist()==list(range(1,101)) and "y" not in frame
    assert frame[ARMS].isin(range(68)).all().all()
    changes = int((frame.G17!=frame.E).sum())
    desc = dict(changes=changes,min_p=min(1.,2.**(1-changes)), duplicates=int(frame.duplicate.sum()),
                repeated_positions=int(frame["repeat"].sum()), distinct=int(frame["first"].nunique()))
    (OUT/"blind.json").write_text(json.dumps(desc, indent=2)+"\n")
    print(desc)


def score():
    frame = pd.read_csv(OUT/"predictions.csv")
    assert frame.i.tolist()==list(range(1,101)) and "y" not in frame
    answers = data.column("answers")
    with open("data/key.json","x") as f:
        json.dump(answers,f)
    frame["y"] = extract(answers)
    frame.to_csv(OUT/"scored.csv", index=False)
    table(frame).to_csv(OUT/"scores.csv",index=False)
    contrasts(frame).to_csv(OUT/"pairs.csv",index=False)
    if (~frame.duplicate).any():
        contrasts(frame[~frame.duplicate]).to_csv(OUT/"noncopies.csv",index=False)
    result=decision(frame)
    (OUT/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)

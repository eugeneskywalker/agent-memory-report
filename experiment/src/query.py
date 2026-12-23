"""Только этап вопросов. Ни один пример не попадает в память."""
import csv
import json
from pathlib import Path

import numpy as np


def fetch():
    from data import column
    import lexical
    from metric import Index, terms

    texts = column("questions")
    assert len(texts)==100 and all(isinstance(t,str) for t in texts)
    past = [json.loads(line) for line in Path("data/texts.jsonl").read_text().splitlines()]
    y = np.loadtxt("data/feedback.csv", delimiter=",", skiprows=1, dtype=int)[:,1]
    indices = [Index(), Index()]
    for idx, bags in zip(indices, zip(*map(terms, past))):
        idx.append(bags)
    a = lexical.predict(indices, texts, y)
    seen = set(past)
    rows = [dict(i=i, A=int(k), duplicate=t in seen, repeat=texts.count(t)>1,
                 first=texts.index(t)+1) for i,(t,k) in enumerate(zip(texts,a),1)]
    with open("data/queries.json","x") as f:
        json.dump(dict(questions=texts, rows=rows), f)


def predict():
    import torch
    from encode import encode, load
    from pilot import SEEDS, Projection, Reader, whiten

    torch.use_deterministic_algorithms(True)
    batch = json.loads(Path("data/queries.json").read_text())
    texts = batch["questions"]
    tok, model = load()
    q = np.vstack([encode(texts[i:i+64], tok, model)[0] for i in range(0,len(texts),64)])
    blocks, labels = np.loadtxt("data/feedback.csv", dtype=int, delimiter=",", skiprows=1).T
    raw = torch.from_numpy(np.vstack([np.load("data/x.npy"),q])).cuda()
    n = len(labels)
    r = Reader(labels, raw.device)
    x = raw - raw[:int((blocks==1).sum())].mean(0)
    c = raw - raw[:n].mean(0)
    out = dict(E=r.predict(x,n), C=r.predict(c,n), W=r.predict(whiten(c,n),n))
    with np.load("results/weights.npz") as weights:
        for seed in SEEDS:
            for arm in "GFS":
                k = f"{arm}{seed}"
                layer = Projection(x.size(1),seed)
                layer.load_state_dict({v:torch.from_numpy(weights[k+"_"+v]) for v in ("v","u")})
                out[k] = r.predict(x, n, layer.cuda().eval())
    assert all(np.isin(vals,labels).all() for vals in out.values())
    rows = batch["rows"]
    with open("results/predictions.csv","x", newline="") as f:
        writer = csv.DictWriter(f, [*rows[0], *out], lineterminator="\n")
        writer.writeheader()
        for i,row in enumerate(rows):
            writer.writerow(dict(row, **{k:int(vals[i]) for k,vals in out.items()}))

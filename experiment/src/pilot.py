"""Последовательная проверка. Метки текущего блока нужны только после прогноза."""
import csv
import hashlib
import json
import os
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from reader import Projection, Reader, train_block, whiten

SEEDS = (17, 43, 101)


def fingerprint(layer):
    digest = hashlib.sha256()
    for p in layer.parameters():
        digest.update(p.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class Run:
    def __init__(self, dim, seed, device):
        self.g = Projection(dim, seed).to(device)
        self.s = deepcopy(self.g)
        self.f = None
        self.rng = np.random.default_rng(seed)
        self.opt = [torch.optim.AdamW(layer.parameters(), lr=.002, weight_decay=.01,
                                      foreach=False) for layer in (self.g, self.s)]

    def predict(self, reader, x, n, block):
        g = reader.predict(x, n, self.g)
        f = g.copy() if self.f is None else reader.predict(x, n, self.f)
        if block == 14:
            np.testing.assert_array_equal(g, f)
        return dict(G=g, F=f, S=reader.predict(x, n, self.s))

    def receive(self, reader, x, n, block, ids, targets):
        shuffled = self.rng.permutation(targets)
        train_block(self.g, self.opt[0], reader, x, n, ids, targets)
        train_block(self.s, self.opt[1], reader, x, n, ids, shuffled)
        if block == 13:
            self.f = deepcopy(self.g).requires_grad_(False)
        assert self.g.u.count_nonzero() > 0
        return dict(G=fingerprint(self.g), S=fingerprint(self.s),
                    F=fingerprint(self.f) if self.f is not None else None,
                    diff=int((shuffled != targets).sum()), U=float(self.g.u.detach().norm()))


def forecast(raw, first, labels, block, runs):
    n = len(labels)
    reader = Reader(labels, raw.device)
    x, c = raw - first, raw - raw[:n].mean(0)
    pred = dict(E=reader.predict(x, n), C=reader.predict(c, n), W=reader.predict(whiten(c, n), n))
    for seed, run in runs.items():
        for arm, values in run.predict(reader, x, n, block).items():
            if block == 2:
                np.testing.assert_array_equal(values, pred["E"])
            pred[f"{arm}{seed}"] = values
    return reader, x, pred


def update(runs, reader, x, n, block, gold):
    ids = np.flatnonzero(np.isin(gold, reader.codes))
    targets = np.searchsorted(reader.codes, gold[ids])
    states = {s: run.receive(reader, x, n, block, ids, targets) for s, run in runs.items()}
    return dict(used=len(ids), states=states)


def replay(features, blocks, codes, writer, trail):
    runs = {s: Run(features.size(1), s, features.device) for s in SEEDS}
    n = int((blocks == 1).sum())
    first = features[:n].mean(0)
    memory = codes[:n].copy()
    for b in range(2, 28):
        stop = n + int((blocks == b).sum())
        assert len(memory) == n and blocks[n-1] == b-1 and (blocks[n:stop] == b).all()
        reader, x, pred = forecast(features[:stop], first, memory, b, runs)
        if b == 2:
            writer.writerow(["index", "block", *pred])
        writer.writerows(zip(range(n, stop), [b]*(stop-n), *pred.values(), strict=True))
        sig = hashlib.sha256(np.column_stack(list(pred.values())).tobytes()).hexdigest()
        gold = codes[n:stop]
        change = update(runs, reader, x, n, b, gold)
        row = dict(block=b, past=n, size=stop-n, classes=len(reader.codes), pred=sig, **change)
        print(json.dumps(row), file=trail, flush=True)
        memory = np.concatenate([memory, gold])
        n = stop
    np.testing.assert_array_equal(memory, codes)
    return {f"{name}{s}_{k}": param.detach().cpu().numpy()
            for s, run in runs.items() for name, layer in [("G",run.g), ("F",run.f), ("S",run.s)]
            for k,param in layer.named_parameters()}


def main():
    torch.use_deterministic_algorithms(True)
    x = torch.from_numpy(np.load("data/x.npy")).cuda()
    blocks, y = np.loadtxt("data/feedback.csv", dtype=int, delimiter=",", skiprows=1).T
    assert x.shape == (len(y), 1024) and torch.isfinite(x).all()
    start = time.perf_counter()
    with open("results/dense.csv", "w", newline="") as f, open("results/trail.jsonl", "w") as t:
        weights = replay(x, blocks, y, csv.writer(f, lineterminator="\n"), t)
    np.savez("results/weights.npz", **weights)
    meta = dict(gpu=torch.cuda.get_device_name(), seeds=SEEDS, job=os.getenv("SLURM_JOB_ID"),
                seconds=time.perf_counter()-start, peak_bytes=torch.cuda.max_memory_allocated(),
                torch=torch.__version__, numpy=np.__version__)
    print(meta)
    Path("results/training.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    main()

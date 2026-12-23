"""Статическая лексика E прежнего CLINC150 (в пилоте обозначена A)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from aggregate import rank
from metric import Index, terms


def predict(indices, texts, labels):
    pairs = [idx.transform(bags) for idx, bags in zip(indices, zip(*map(terms, texts)))]
    units = [np.zeros(len(idx.vocab)) for idx in indices]
    codes, _, scores = rank(pairs, labels, units)
    return codes[scores.mean(axis=2).argmax(axis=1)]


def main():
    texts = [json.loads(line) for line in Path("data/texts.jsonl").read_text().splitlines()]
    rows = pd.read_csv("data/feedback.csv")
    indices = [Index(), Index()]
    labels = np.empty(0, dtype=int)
    results = []
    for b, part in rows.groupby("block", sort=False):
        lines = [texts[i] for i in part.index]
        if b > 1:
            assert len(labels) == part.index.min()
            results.append(predict(indices, lines, labels))
        for idx, bags in zip(indices, zip(*map(terms, lines))):
            idx.append(bags)
        labels = np.r_[labels, part.y.to_numpy()]
    out = rows.loc[rows.block > 1, ["block"]].assign(A=np.concatenate(results))
    out.to_csv("data/lexical.csv", index_label="index")


if __name__ == "__main__":
    main()

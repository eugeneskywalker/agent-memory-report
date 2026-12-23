"""Диагональная метрика для поиска размеченных примеров."""
import re
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix, vstack



def terms(text):
    words = re.findall(r"\w+", text.casefold())
    phrase = " ".join(words)
    return Counter(words), Counter(phrase[i:i+3] for i in range(len(phrase)-2))


def matrix(bags, vocab):
    cols, vals, ptr = [], [], [0]
    for bag in bags:
        for key, count in bag.items():
            if key in vocab:
                cols.append(vocab[key])
                vals.append(count)
        ptr.append(len(cols))
    return csr_matrix((vals, cols, ptr), shape=(len(bags), len(vocab)), dtype=float)


def normalize(x):
    size = np.sqrt(x.multiply(x).sum(axis=1).A1)
    return x.multiply((1 / np.where(size, size, 1))[:, None]).tocsr()


class Index:
    def __init__(self):
        self.vocab = {}
        self.memory = csr_matrix((0, 0), dtype=float)

    def append(self, bags):
        for bag in bags:
            for key in bag:
                self.vocab.setdefault(key, len(self.vocab))
        self.memory.resize((self.memory.shape[0], len(self.vocab)))
        self.memory = vstack((self.memory, matrix(bags, self.vocab)), format="csr")

    def transform(self, bags):
        n = self.memory.shape[0]
        idf = 1 + np.log((1 + n) / (1 + self.memory.getnnz(axis=0)))
        return normalize(matrix(bags, self.vocab).multiply(idf)), normalize(self.memory.multiply(idf))



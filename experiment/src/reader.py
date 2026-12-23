"""Память размеченных векторов. Параметров на класс нет."""
import math

import numpy as np
import torch
import torch.nn.functional as fn
from torch import nn


class Projection(nn.Module):
    """Общая остаточная метрика для обеих сторон поиска."""

    def __init__(self, dim, seed):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        bound = 1 / math.sqrt(dim)
        self.v = nn.Parameter(torch.empty(32, dim).uniform_(-bound, bound, generator=gen))
        self.u = nn.Parameter(torch.zeros(dim, 32))

    def forward(self, x):
        return x + (x @ self.v.T) @ self.u.T


class Reader:
    """Компактная таблица индексов только для уже встреченных кодов."""

    def __init__(self, labels, device):
        self.codes, local, n = np.unique(labels, return_inverse=True, return_counts=True)
        self.local = local
        index = np.full((len(n), max(3, max(n))), len(labels), dtype=np.int64)
        for i in range(len(n)):
            index[i, :n[i]] = np.flatnonzero(local == i)
        self.index = torch.as_tensor(index, device=device)
        self.denom = torch.as_tensor(n.clip(max=3), device=device)

    def scores(self, q, mem):
        sim = fn.normalize(q) @ fn.normalize(mem).T
        # Столбец за концом памяти заполняет недостающие места в коротких классах.
        padded = fn.pad(sim, (0, 1), value=-torch.inf)
        top = padded[:, self.index].topk(3, dim=2).values
        return top.masked_fill(top.isneginf(), 0).sum(2) / self.denom

    @torch.no_grad()
    def predict(self, x, n, layer=None):
        z = layer(x) if layer is not None else x
        scores = self.scores(z[n:], z[:n])
        assert torch.isfinite(scores).all()
        return self.codes[scores.argmax(1).cpu().numpy()]


@torch.no_grad()
def whiten(centered, n):
    """Обратный фактор Холецкого даёт тот же косинус, что симметричное отбеливание."""
    x = centered.double()
    cov = (x[:n].T @ x[:n]) / n
    ridge = .1 * cov.diagonal().mean()
    cov.mul_(.9).diagonal().add_(ridge)
    factors = torch.linalg.cholesky(cov)
    return torch.linalg.solve_triangular(factors, x.T, upper=False).T.float()


def train_block(layer, optimizer, reader, x, n, ids, targets):
    qids = torch.as_tensor(ids, device=x.device) + n
    y = torch.as_tensor(targets, device=x.device)
    for _ in range(3):
        for k in range(0, len(ids), 64):
            window = slice(k, k + 64)
            optimizer.zero_grad(set_to_none=True)
            scores = reader.scores(layer(x[qids[window]]), layer(x[:n]))
            loss = fn.cross_entropy(scores / .05, y[window])
            loss.backward()
            nn.utils.clip_grad_norm_(layer.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
    assert torch.isfinite(layer.v).all() and torch.isfinite(layer.u).all()

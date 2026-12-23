"""Контроль расчёта на искусственных векторах, без чтения данных опыта."""
import numpy as np
import torch
import torch.nn.functional as fn

from pilot import Run, forecast, update
from reader import Projection, Reader, whiten


def check_scores(x, y):
    n = len(y)
    reader = Reader(y, x.device)
    sim = (fn.normalize(x[n:]) @ fn.normalize(x[:n]).T).cpu().numpy()
    truth = np.stack([np.sort(sim[:, y == k], axis=1)[:, -3:].mean(1) for k in np.unique(y)], axis=1)
    np.testing.assert_allclose(reader.scores(x[n:], x[:n]).cpu(), truth, atol=1e-6)
    np.testing.assert_array_equal(reader.predict(x*0, n), np.full(len(x)-n, y.min()))
    torch.testing.assert_close(Projection(x.size(1), 17).cuda()(x), x, atol=0, rtol=0)


def check_whiten(x, n):
    x = x - x[:n].mean(0)
    z = whiten(x, n).double()
    c = x[:n].double().T @ x[:n].double() / n
    target = x.double() @ torch.linalg.inv(.9*c + .1*c.diag().mean()*torch.eye(c.size(0), device=x.device,
                                                                          dtype=c.dtype)) @ x.double().T
    torch.testing.assert_close(z @ z.T, target, atol=1e-4, rtol=1e-5)


def check_order(x, y):
    n = len(y)
    run = Run(x.size(1), 17, x.device)
    reader, features, pred = forecast(x, x[:n].mean(0), y, 2, {17:run})
    old = pred["G17"].copy()
    gold = np.array([8, 7, 3, 999])
    row = update({17:run}, reader, features, n, 2, gold)
    assert row["used"] == 3 and 999 not in reader.codes
    np.testing.assert_array_equal(old, pred["G17"])
    assert run.g.v.grad.norm() > 0 and run.g.u.grad.norm() > 0


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(2026)
    labels = np.array([8, 8, 3, 7, 3, 3, 3, 8, 2, 2])
    vectors = torch.randn(14, 15, device="cuda")
    check_scores(vectors, labels)
    check_whiten(vectors, len(labels))
    check_order(vectors, labels)
    print("OK: top3/short classes, tie, identity, W, unseen label, gradients")

"""Для каждого кода объединяем сильнейшее совпадение и поддержку группы."""
import numpy as np
from scipy.sparse import csr_matrix

from metric import normalize


def evidence(q, m, weights, groups):
    root = np.exp(weights / 2)
    q, m = (normalize(x.multiply(root)) for x in (q, m))
    scores = (q @ m.T).toarray()
    center = normalize(groups @ m)
    sim = (q @ center.T).toarray()
    top = []
    for i in range(groups.shape[0]):
        ids = groups.indices[groups.indptr[i]:groups.indptr[i+1]]
        k = min(len(ids),3)
        top.append(np.partition(scores[:,ids],-k,axis=1)[:,-k:].mean(axis=1))
    peak = np.maximum.reduceat(scores[:,groups.indices],groups.indptr[:-1],axis=1)
    return scores, np.stack([peak, np.array(top).T, sim],axis=2)


def rank(pairs, labels, weights):
    """Одна шкала весов для единичного соседа, тройки и центроида."""
    codes, local = np.unique(labels,return_inverse=True)
    groups = csr_matrix((np.ones(len(labels)),(local,np.arange(len(labels)))))
    (w,a),(c,b) = [evidence(q,m,v,groups) for (q,m),v in zip(pairs,weights)]
    features = np.concatenate([a,b],axis=2)
    return codes, (w+c)*.5, features

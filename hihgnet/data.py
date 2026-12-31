"""Processed ROI time series -> windowed Pearson FC and binary Lasso incidence."""
import csv
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Lasso
from sklearn.model_selection import StratifiedKFold

ROI_COUNT = {'COBRE': 118, 'cannabis': 90}
_ALIASES = {'cobre': 'COBRE', 'cannabis': 'cannabis'}


def canonical_dataset(name):
    key = str(name).strip().lower()
    if key not in _ALIASES:
        raise ValueError(f'Unknown dataset {name!r}; expected COBRE or Cannabis')
    return _ALIASES[key]


def hypergraph(window, alpha):
    n = window.shape[1]
    edges = {}
    for anchor in range(n):
        others = np.delete(np.arange(n), anchor)
        fit = Lasso(alpha=alpha, max_iter=5000, tol=1e-4)
        fit.fit(window[:, others], window[:, anchor])
        members = [anchor] + others[fit.coef_ != 0].tolist()
        edges[tuple(sorted(members))] = None  # deduplicate in first-occurrence order
    incidence = np.zeros((n, n), dtype=np.float32)
    for j, members in enumerate(edges):
        incidence[list(members), j] = 1
    return incidence


def windows(series, count=9, ratio=0.75, alpha=0.30, build_hypergraph=True):
    x = np.asarray(series, dtype=np.float64)
    if x.ndim != 2 or not 2 <= x.shape[1] <= 512 or not np.isfinite(x).all():
        raise ValueError('Expected a finite [frames, ROIs] matrix')
    length = math.floor(len(x) * ratio)
    if count < 2 or length < 2 or len(x) - length < count - 1 or alpha <= 0:
        raise ValueError('Check frame count, window settings and Lasso penalty')
    n = x.shape[1]
    fc, incidence = [], []
    for j in range(count):
        start = j * (len(x) - length) // (count - 1)
        z = x[start:start + length]
        if (np.ptp(z, axis=0) == 0).any():
            raise ValueError(f'Constant ROI in window {j}')
        corr = np.corrcoef(z, rowvar=False)
        if not np.isfinite(corr).all():
            raise ValueError(f'Non-finite correlation in window {j}')
        fc.append(corr.astype(np.float32))
        incidence.append(hypergraph(z, alpha) if build_hypergraph else np.eye(n, dtype=np.float32))
    return np.stack(fc), np.stack(incidence)


def normalize(fc):
    """Differentiate through this same normalization in the IG path."""
    matrix = fc.double()
    rows = matrix / (matrix.square().mean(-1, keepdim=True) + 1e-8).sqrt()
    return torch.nn.functional.pad(rows.float(), (0, 512 - fc.shape[-1]))


def read_cohort(manifest, dataset, **settings):
    dataset = canonical_dataset(dataset)
    manifest = Path(manifest)
    with manifest.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    paths, ids, labels, fc, h = set(), [], [], [], []
    for row in rows:
        path = (manifest.parent / row['path']).resolve()
        identifier = row['id'].strip()
        if not identifier or identifier in ids or path in paths:
            raise ValueError('Each subject must have one distinct ID and file')
        paths.add(path)
        ids.append(identifier)
        labels.append(int(row['label']))
        series = np.loadtxt(path, dtype=np.float64, ndmin=2)
        if series.shape[1] != ROI_COUNT[dataset]:
            raise ValueError(f'Expected {ROI_COUNT[dataset]} columns in {path.name}')
        f, incidence = windows(series, **settings)
        fc.append(f)
        h.append(incidence)
    return torch.from_numpy(np.stack(fc)), torch.from_numpy(np.stack(h)), np.array(labels), ids


def splits(labels, seed=42):
    if set(labels) != {0, 1} or min(np.bincount(labels)) < 10:
        raise ValueError('Stratified ten-fold evaluation requires at least 10 subjects per class')
    splitter = StratifiedKFold(10, shuffle=True, random_state=seed)
    ids = np.arange(len(labels))
    held = [test for _, test in splitter.split(ids, labels)]
    for i, test in enumerate(held):
        val = held[(i + 1) % 10]
        train = np.setdiff1d(ids, np.concatenate((val, test)))
        yield train, val, test


def epoch_order(size, fold, epoch, seed=None):
    rng = np.random.default_rng() if seed is None else np.random.default_rng([abs(int(seed)), fold, epoch])
    return rng.permutation(size)


def train_rms(x, train):
    # Include padded columns in the denominator and accumulate per subject in FP64.
    energy = sum(float(x[i].double().square().sum()) for i in train)
    return math.sqrt(energy / (len(train) * x[0].numel()))

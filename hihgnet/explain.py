"""Validation-only undirected edge attribution and replacement under fixed H."""
import hashlib
import json

import numpy as np
import torch

from .data import normalize

FRACTIONS = (0., .05, .10, .20, .30)


def explain_subject(model, fc, incidence, baseline, rms, random_key):
    """Single subject. The baseline is the training mean raw FC for each window."""
    model.eval()
    device = next(model.parameters()).device
    fc, incidence = fc.to(device).double(), incidence.to(device)
    i, j = torch.triu_indices(fc.size(-1), fc.size(-1), 1, device=device)
    origin = baseline.to(device).double()[:, i, j]
    observed = fc[:, i, j]
    delta = observed - origin

    def logits(edges):
        matrices = torch.diag_embed(fc.diagonal(dim1=-2, dim2=-1)).expand(len(edges), -1, -1, -1).clone()
        matrices[:, :, i, j] = edges
        matrices[:, :, j, i] = edges
        return model(normalize(matrices) / rms, incidence.expand(len(edges), -1, -1, -1))

    for intervals in (32, 64):
        alphas = torch.arange(intervals + 1, device=device, dtype=torch.float64) / intervals
        weights = torch.ones(intervals + 1, device=device, dtype=torch.float64)
        weights[0] = weights[-1] = 0.5
        gradient = torch.zeros_like(origin)
        for start in range(0, intervals + 1, 16):
            sl = slice(start, min(start + 16, intervals + 1))
            edges = (origin.unsqueeze(0) + alphas[sl, None, None] * delta.unsqueeze(0)).requires_grad_(True)
            out = logits(edges)
            margins = out[:, 1] - out[:, 0]
            if start == 0:
                base_margin = margins[0].item()
            if sl.stop == intervals + 1:
                z = out[-1].detach()
                end_margin = margins[-1].item()
            grad = torch.autograd.grad(margins.sum(), edges)[0]
            gradient += (grad * weights[sl, None, None]).sum(0)
        ig = delta * gradient / intervals
        change = end_margin - base_margin
        error = ig.sum().item() - change
        passed = abs(error) <= .001 + .01 * abs(change)
        if passed:
            break

    direction = 1 if z.argmax().item() == 1 else -1
    support = ig.sum(0).cpu().numpy() * direction
    ranked = np.lexsort((np.arange(len(i)), -support))
    orders = [ranked]
    for rep in range(20):
        digest = hashlib.sha256(f'{random_key}|{rep}'.encode()).digest()
        orders.append(np.random.default_rng(int.from_bytes(digest[:8], 'little')).permutation(len(i)))
    drops = np.zeros((len(orders), len(FRACTIONS)))
    tasks = [(k, col, order[:int(len(i) * fraction)])
             for k, order in enumerate(orders)
             for col, fraction in enumerate(FRACTIONS[1:], 1)
             if int(len(i) * fraction) > 0]
    if delta.any() and tasks:
        with torch.no_grad():
            for start in range(0, len(tasks), 31):
                chunk = tasks[start:start + 31]
                altered = observed.unsqueeze(0).expand(len(chunk) + 1, -1, -1).clone()
                for idx, (_, _, chosen) in enumerate(chunk, 1):
                    cols = torch.as_tensor(chosen, dtype=torch.long, device=device)
                    altered[idx, :, cols] = origin[:, cols]
                pred = logits(altered).tolist()
                orig_a, orig_b = pred[0]
                original_margin = orig_b - orig_a
                for (k, col, _), (a, b) in zip(chunk, pred[1:]):
                    drops[k, col] = direction * (original_margin - (b - a))
    areas = ((drops[:, :-1] + drops[:, 1:]) * .5) @ np.diff(FRACTIONS)
    return ig.cpu().numpy(), dict(intervals=intervals, residual=error, passed=passed,
                                  ranked_drop=drops[0].tolist(), random_drop=drops[1:].mean(0).tolist(),
                                  ranked_area=float(areas[0]), random_area=float(areas[1:].mean()))


def explain_fold(model, fc, h, ids, train, val, rms, dataset, fold, out):
    baseline = sum(fc[i].double() for i in train) / len(train)
    rows = []
    for pos, index in enumerate(val):
        key = f'{dataset}|{fold}|{ids[index]}'
        ig, stats = explain_subject(model, fc[index], h[index], baseline, rms, key)
        np.save(out / f'fold{fold:02d}_val{pos:03d}.npy', ig)
        rows.append(dict(validation_position=pos, **stats))
    (out / f'fold{fold:02d}_ig.json').write_text(json.dumps(rows, indent=2, allow_nan=False), encoding='utf8')


def summarize(fc, labels, plans, out):
    """Average normalized IG across validation subjects, then contrast measured FC."""
    count, t, n, _ = fc.shape
    i, j = np.triu_indices(n, k=1)
    total = np.zeros((t, len(i)))
    folds, flagged, zero = [], 0, 0
    for fold, (_, val, _) in enumerate(plans, 1):
        rows = json.loads((out / f'fold{fold:02d}_ig.json').read_text(encoding='utf8'))
        for pos in range(len(val)):
            ig = np.abs(np.load(out / f'fold{fold:02d}_val{pos:03d}.npy', allow_pickle=False))
            mass = ig.sum()
            if mass > 0:
                total += ig / mass
            else:
                zero += 1
            flagged += int(not rows[pos]['passed'])
        folds.append({k: float(np.mean([row[k] for row in rows]))
                      for k in ('ranked_area', 'random_area')})
    total /= count
    edges = total.sum(0)
    roi = np.zeros(n)
    np.add.at(roi, i, edges * .5)
    np.add.at(roi, j, edges * .5)
    if edges.sum() <= 0:
        top_edges = []
    else:
        top = np.lexsort((np.arange(len(i)), -edges))[:50]
        raw = fc.numpy()[:, :, i[top], j[top]].astype(np.float64)
        limit = np.nextafter(np.float32(1), np.float32(0))
        z = np.arctanh(np.clip(raw, -limit, limit)).mean(1)
        diff = z[labels == 1].mean(0) - z[labels == 0].mean(0)
        boundary = (np.abs(raw) == 1).any(1).sum(0)
        top_edges = [dict(i=int(i[e]), j=int(j[e]), share_pct=100*float(edges[e]),
                          delta_z=float(diff[k]), boundary_subjects=int(boundary[k]))
                     for k, e in enumerate(top)]
    report = dict(top_edges=top_edges, roi_pct=(100*roi).tolist(),
                  window_pct=(100*total.sum(1)).tolist(), fold_areas=folds,
                  flagged=flagged, zero_mass=zero)
    (out / 'attribution.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')

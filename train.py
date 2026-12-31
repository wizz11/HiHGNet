"""Run one model variant. A fresh output directory keeps evaluations separate."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import torch

from hihgnet.data import ROI_COUNT, canonical_dataset, normalize, read_cohort, splits
from hihgnet.engine import fit, predict, scores
from hihgnet.model import HiHGNet, VARIANTS


def _load_checkpoint(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:
        return torch.load(path, map_location='cpu')


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=canonical_dataset, choices=tuple(ROI_COUNT), required=True,
                        help='Cohort name (COBRE or Cannabis, case-insensitive)')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--variant', choices=VARIANTS, default='full')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--fold', type=int, choices=range(1, 11), help='Default: all ten folds')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--seed', type=int, default=None,
                        help='Optional random seed for model initialization and training')
    parser.add_argument('--validation-only', action='store_true', help='Skip all test predictions')
    parser.add_argument('--explain', action='store_true', help='Run IG on validation subjects')
    parser.add_argument('--windows', type=int, default=9)
    parser.add_argument('--ratio', type=float, default=.75)
    parser.add_argument('--alpha', type=float, default=.30)
    parser.add_argument('--groups', type=int, default=8)
    parser.add_argument('--hidden', type=int, default=6)
    parser.add_argument('--fusion', type=float, default=.5)
    parser.add_argument('--lr', type=float, default=.001)
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0 or args.out.exists():
        parser.error('Use positive epochs and learning rate and a new output directory')
    return args


def run(args):
    torch.set_num_threads(1)
    need_hg = args.variant in ('full', 'no_recurrence')
    fc, h, labels, ids = read_cohort(args.manifest, args.dataset, count=args.windows,
                                     ratio=args.ratio, alpha=args.alpha, build_hypergraph=need_hg)
    x = torch.stack([normalize(subject) for subject in fc])
    plans = list(splits(labels))
    args.out.mkdir(parents=True, exist_ok=False)
    settings = {k: v for k, v in vars(args).items() if k not in ('manifest', 'out')}
    settings.update(n_roi=x.size(-2))
    (args.out / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf8')
    rows, pending = [], []
    for fold, (train, val, test) in enumerate(plans, 1):
        if args.fold is not None and args.fold != fold:
            continue
        model, rms, epoch = fit(x, h, labels, train, val, args.dataset, fold, args.variant,
                                args.device, args.epochs, args.hidden, args.groups, args.lr,
                                args.fusion, seed=args.seed)
        path = args.out / f'fold{fold:02d}.pt'
        torch.save(dict(model=model.state_dict(), train_rms=rms, best_epoch=epoch,
                        fold=fold, settings=settings), path)
        row = dict(fold=fold, best_epoch=epoch)
        if args.explain:
            from hihgnet.explain import explain_fold
            explain_fold(model, fc, h, ids, train, val, rms, args.dataset, fold, args.out)
        if args.validation_only:
            row.update(scores(predict(model, x, h, val, rms, args.device), labels[val]))
        else:
            pending.append((row, test, path))
        rows.append(row)
        print(f'Fold {fold}: selected epoch {epoch}', flush=True)

    if args.explain and args.fold is None:
        from hihgnet.explain import summarize
        summarize(fc, labels, plans, args.out)

    # Finish fitting all requested folds before any held-out test inference.
    outputs = []
    if pending:
        eval_model = HiHGNet(x.size(-2), args.variant, seed=args.seed, hidden=args.hidden,
                             groups=args.groups, fusion=args.fusion).to(args.device)
        for row, test, path in pending:
            checkpoint = _load_checkpoint(path)
            eval_model.load_state_dict(checkpoint['model'])
            logits = predict(eval_model, x, h, test, checkpoint['train_rms'], args.device)
            outputs.append((row, test, logits))
    for row, test, logits in outputs:
        row.update(scores(logits, labels[test]))
    result = {'split': 'validation' if args.validation_only else 'test', 'folds': rows}
    for key in ('ACC', 'BACC', 'AUC'):
        values = [row[key] for row in rows]
        result[key] = dict(mean=mean(values), sample_sd=stdev(values) if len(rows) > 1 else None)
    report = json.dumps(result, indent=2, allow_nan=False)
    (args.out / 'metrics.json').write_text(report, encoding='utf8')
    print(report)


if __name__ == '__main__':
    run(arguments())

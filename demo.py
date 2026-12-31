"""Run a tiny synthetic example through both preprocessing and training."""
import numpy as np
import torch

from hihgnet.data import normalize, splits, windows
from hihgnet.engine import fit, predict


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(33)
    # Small atlas for a quick CPU check. No clinical meaning.
    series = rng.normal(size=(20, 64, 8))
    series[:, :, 1] += series[:, :, 0]
    labels = np.arange(20) % 2
    features = [windows(z) for z in series]
    fc, incidence = [torch.from_numpy(np.stack(items)) for items in zip(*features)]
    x = normalize(fc)
    train, val, test = next(splits(labels))
    model, rms, epoch = fit(x, incidence, labels, train, val, 'COBRE', 1, 'full', 'cpu', epochs=2)
    logits = predict(model, x, incidence, test, rms, 'cpu')
    print('Synthetic inputs:', tuple(x.shape), 'incidence:', tuple(incidence.shape))
    print('Selected epoch:', epoch, 'logits:', logits.tolist())
    assert logits.shape == (2, 2) and torch.isfinite(logits).all()


if __name__ == '__main__':
    main()

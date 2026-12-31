"""Training, validation-only checkpoint selection and fold-level evaluation."""
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch.nn import functional as F

from .data import canonical_dataset, epoch_order, train_rms
from .model import HiHGNet, objective


def batches(indices):
    for start in range(0, len(indices), 32):
        yield indices[start:start + 32]


def mask_columns(x, generator):
    n = x.size(-2)
    keep = torch.rand(len(x), n, device=x.device, generator=generator) < 0.9
    return x * F.pad(keep[:, None, None, :], (0, 512 - n), value=True)


@torch.no_grad()
def predict(model, x, h, indices, rms, device):
    model.eval()
    return torch.cat([model(x[ix].to(device) / rms, h[ix].to(device)).cpu()
                      for ix in batches(indices)])


def fit(x, h, labels, train, val, dataset, fold, variant, device, epochs=200,
        hidden=6, groups=8, lr=0.001, fusion=0.5, seed=None):
    canonical_dataset(dataset)
    rms = train_rms(x, train)
    model = HiHGNet(x.size(-2), variant, seed=seed, hidden=hidden, groups=groups, fusion=fusion).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    generator = torch.Generator(device=device)
    if seed is not None:
        generator.manual_seed(abs(int(seed)) * 100 + fold)
    else:
        generator.seed()
    best_count, best_epoch, best = -1, None, None
    for epoch in range(1, epochs + 1):
        model.train()
        for ix in batches(train[epoch_order(len(train), fold, epoch, seed)]):
            inputs = mask_columns(x[ix].to(device) / rms, generator)
            targets = torch.as_tensor(labels[ix], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs, h[ix].to(device), return_aux=True)
            loss = objective(outputs, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite loss in fold {fold}, epoch {epoch}')
            loss.backward()
            optimizer.step()
        logits = predict(model, x, h, val, rms, device)
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Non-finite validation output')
        count = int((logits.argmax(1).numpy() == labels[val]).sum())
        if count > best_count:  # earliest epoch wins ties
            best_count, best_epoch = count, epoch
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best)
    model.eval()
    return model, rms, best_epoch


def scores(logits, labels):
    z = logits.detach().cpu().numpy().astype(np.float32)
    preds = z.argmax(1)
    probs = np.exp(z - z.max(axis=1, keepdims=True))
    positive = probs[:, 1] / probs.sum(1)
    return {
        'ACC': 100 * float((preds == labels).mean()),
        'BACC': 100 * float(balanced_accuracy_score(labels, preds)),
        'AUC': 100 * float(roc_auc_score(labels, positive)),
    }

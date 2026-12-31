"""HiHGNet. Axes B, T, N, K denote subjects, windows, ROIs and soft groups."""
from contextlib import nullcontext
import math

import torch
from torch import nn
from torch.nn import functional as F

VARIANTS = ('full', 'no_hypergraph', 'no_recurrence', 'backbone')


def classifier(width):
    return nn.Sequential(nn.Linear(width, 16), nn.ReLU(), nn.Linear(16, 2))


class WindowCell(nn.Module):
    """GRUCell(x, 0) without an unused recurrent weight matrix."""
    def __init__(self, cell):
        super().__init__()
        self.weight_ih = cell.weight_ih
        self.bias_ih = cell.bias_ih
        self.bias_hh = cell.bias_hh

    def forward(self, x, previous):
        ir, iz, candidate = F.linear(x, self.weight_ih, self.bias_ih).chunk(3, -1)
        br, bz, bn = self.bias_hh.chunk(3)
        reset = torch.sigmoid(ir + br)
        update = torch.sigmoid(iz + bz)
        return torch.tanh(candidate + reset * bn) * (1 - update)


def gru(inputs, hidden, recurrent):
    cell = nn.GRUCell(inputs, hidden)
    return cell if recurrent else WindowCell(cell)


class HiHGNet(nn.Module):
    """Main logits by default. Request auxiliary logits only for training."""
    def __init__(self, n_roi, variant='full', seed=None, hidden=6, groups=8, fusion=0.5):
        super().__init__()
        if variant not in VARIANTS or not 2 <= n_roi <= 512 or min(hidden, groups) < 1:
            raise ValueError('Invalid variant or dimensions')
        self.n_roi, self.variant = n_roi, variant
        self.hidden, self.groups = hidden, groups
        if not 0 <= fusion <= 1:
            raise ValueError('Fusion weight must be in [0, 1]')
        self.fusion = fusion
        scope = torch.random.fork_rng(devices=[]) if seed is not None else nullcontext()
        with scope:
            if seed is not None:
                torch.manual_seed(int(seed))
            self.compress = nn.Linear(512, 32)
            self.classifier = classifier(n_roi * 32)
            if variant in ('full', 'no_recurrence'):
                self.a = nn.Parameter(torch.zeros(32))
            if variant != 'backbone':
                self.D = nn.Parameter(torch.randn(hidden, 32) / math.sqrt(32))
                bound = 1 / math.sqrt(groups)
                self.hierarchy_logits = nn.Parameter(
                    torch.empty(n_roi, groups).uniform_(-bound, bound))
                self.hierarchy_L = nn.Parameter(torch.zeros(32, hidden))
                recurrent = variant != 'no_recurrence'
                self.hierarchy_group_gru = gru(hidden, hidden, recurrent)
                self.hierarchy_roi_gru = gru(2 * hidden, hidden, recurrent)
            if variant in ('full', 'no_recurrence'):
                self.aux_sp = classifier(32 * n_roi)
            if variant in ('full', 'no_hypergraph'):
                self.aux_tm = classifier(hidden * n_roi)

    def spatial(self, z, incidence):
        # Eqs. 3–4. Zero columns correspond to padded hyperedges.
        edge_size = incidence.sum(-2).clamp_min(1).unsqueeze(-1)
        degree = incidence.sum(-1).clamp_min(1).unsqueeze(-1)
        edge_mean = (incidence.transpose(-1, -2) @ z) / edge_size
        neighbor_mean = (incidence @ edge_mean) / degree
        return z + self.a.tanh() * (neighbor_mean - z)

    def temporal(self, u):
        # Shared group indices support recurrence even when hyperedges change.
        original_shape = u.shape[:3]
        if self.variant == 'no_recurrence':
            # Process each window as a separate one-step sequence.
            u = u.flatten(0, 1).unsqueeze(1)
        v = F.linear(u, self.D)
        b, t, n, d = v.shape
        k = self.groups
        membership = self.hierarchy_logits.softmax(-1)  # A: [N,K]
        down = membership.T / membership.sum(0).clamp_min(1e-8).unsqueeze(-1)
        pooled = torch.bmm(down.expand(b*t, -1, -1), v.reshape(b*t, n, d))
        instant = torch.bmm(membership.expand(b*t, -1, -1), pooled)
        residual = v - instant.reshape(b, t, n, d)
        pooled = pooled.reshape(b, t, k, d)

        group_state = v.new_zeros(b*k, d)
        roi_state = v.new_zeros(b*n, d)
        fine, coarse = [], []
        for w in range(t):
            group_state = self.hierarchy_group_gru(pooled[:, w].reshape(b*k, d), group_state)
            returned = torch.bmm(membership.expand(b, -1, -1), group_state.view(b, k, d))
            roi_input = torch.cat((residual[:, w], returned), dim=-1)
            roi_state = self.hierarchy_roi_gru(roi_input.reshape(b*n, 2*d), roi_state)
            fine.append(roi_state.view(b, n, d))
            coarse.append(returned)
        fine, coarse = torch.stack(fine, 1), torch.stack(coarse, 1)
        joint = (1 - self.fusion) * fine + self.fusion * coarse
        return joint.reshape(*original_shape, d)

    def forward(self, x, incidence, *, return_aux=False):
        """x [B,T,N,512], incidence [B,T,N,E]. Keep atlas order at readout."""
        if x.ndim != 4 or x.shape[-2:] != (self.n_roi, 512):
            raise ValueError('Expected [batch, windows, n_roi, 512]')
        z = F.relu(self.compress(x))
        u = self.spatial(z, incidence) if hasattr(self, 'a') else z
        features = u
        if self.variant != 'backbone':
            joint = self.temporal(u)
            features = u + F.linear(joint, self.hierarchy_L)
        main = self.classifier(features.mean(1).flatten(1))
        if not return_aux:
            return main
        sp = self.aux_sp(u.mean(1).flatten(1)) if hasattr(self, 'aux_sp') else None
        tm = self.aux_tm(joint.mean(1).flatten(1)) if hasattr(self, 'aux_tm') else None
        return main, sp, tm


def objective(outputs, labels, spatial_weight=0.35, temporal_weight=0.50):
    main, spatial, temporal = outputs
    loss = F.cross_entropy(main, labels)
    if spatial is not None:
        loss = loss + spatial_weight * F.cross_entropy(spatial, labels)
    if temporal is not None:
        loss = loss + temporal_weight * F.cross_entropy(temporal, labels)
    return loss

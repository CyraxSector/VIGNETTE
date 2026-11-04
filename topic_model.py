"""
VIGNETTE topic model with batched GAT encoders over each patient's tokens.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import LayerNorm


class GATLayer(nn.Module):
    # VGNN's GraphLayer (concat=True) for a batch of padded token sets; adj[b, i, j] lets node i attend to node j
    def __init__(self, dim, heads=4, dropout=0.0, alpha=0.1, residual=False):
        super().__init__()
        self.dim, self.heads, self.residual = dim, heads, residual
        self.W = nn.ModuleList([nn.Linear(dim, dim) for _ in range(heads)])
        self.a = nn.ParameterList([nn.Parameter(torch.empty(1, 2 * dim)) for _ in range(heads)])
        # As in VGNN, a single head is not projected
        self.V = nn.Linear(heads * dim, dim) if heads > 1 else None
        self.norm = LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.leakyrelu = nn.LeakyReLU(alpha)
        for w in self.W:
            nn.init.xavier_normal_(w.weight)
        for a in self.a:
            nn.init.xavier_normal_(a)

    def forward(self, h, adj):
        # h: B x L x dim, adj: B x L x L (bool)
        has = adj.any(-1, keepdim=True)
        out = []
        for W, a in zip(self.W, self.a):
            wh = W(h)
            e = (wh @ a[0, :self.dim]).unsqueeze(2) + (wh @ a[0, self.dim:]).unsqueeze(1)
            e = self.leakyrelu(e) / np.sqrt(self.dim * self.heads)
            # Rows without neighbours (padding) get zero output instead of a softmax over nothing
            att = torch.softmax(e.masked_fill(~adj, float('-inf')).masked_fill(~has, 0.0), dim=-1) * has
            out.append(att @ wh)
        h_new = self.dropout(torch.cat(out, dim=-1))
        if self.V is not None:
            h_new = self.V(h_new)
        h_new = F.elu(self.norm(h_new))
        return h + h_new if self.residual else h_new


def complete_graph(mask):
    # mask: B x L (bool), real tokens; every real token attends to every real token, itself included
    return mask.unsqueeze(2) & mask.unsqueeze(1)

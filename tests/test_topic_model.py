"""
Batched GAT layer of the VIGNETTE topic model on random tensors (no real patient data).
"""
import os

os.environ['VIGNETTE_DEVICE'] = 'cpu'

import pytest
import torch

from model import GraphLayer
from topic_model import GATLayer, complete_graph

D, N = 16, 20


def vgnn_layer(heads, seed=0):
    torch.manual_seed(seed)
    ref = GraphLayer(D, D, D, N, heads, dropout=0.0, alpha=0.1, concat=True)
    ref.initialize()
    ref.eval()
    ours = GATLayer(D, heads=heads, dropout=0.0, alpha=0.1)
    for k in range(heads):
        ours.W[k].load_state_dict(ref.W[k].state_dict())
        ours.a[k].data.copy_(ref.a[k].data)
    if heads > 1:
        ours.V.load_state_dict(ref.V.state_dict())
    ours.norm.load_state_dict(ref.norm.state_dict())
    return ref.eval(), ours.eval()


def batch(nodes, emb, length):
    # Pad each patient's node list to `length` with random junk rows that the mask must hide
    h = torch.randn(len(nodes), length, D)
    mask = torch.zeros(len(nodes), length, dtype=torch.bool)
    for b, idx in enumerate(nodes):
        h[b, :len(idx)] = emb[idx]
        mask[b, :len(idx)] = True
    return h, mask


@pytest.mark.parametrize('heads', [1, 4])
def test_matches_vgnn_graph_layer(heads):
    ref, ours = vgnn_layer(heads)
    emb = torch.randn(N, D)
    patients = [[2, 5, 7, 11, 13], [1, 4, 19]]
    h, mask = batch(patients, emb, 7)
    with torch.no_grad():
        out = ours(h, complete_graph(mask))
        for b, idx in enumerate(patients):
            i = torch.tensor(idx)
            edges = torch.stack([i.repeat_interleave(len(idx)), i.repeat(len(idx))])
            expected = ref(edges, emb)[i]
            torch.testing.assert_close(out[b, :len(idx)], expected, rtol=1e-5, atol=1e-5)


def test_mask_blocks_non_neighbours():
    _, layer = vgnn_layer(4)
    h = torch.randn(1, 5, D)
    adj = torch.ones(1, 5, 5, dtype=torch.bool)
    adj[0, 0, 3] = False
    changed = h.clone()
    changed[0, 3] += 10.0
    with torch.no_grad():
        assert torch.allclose(layer(h, adj)[0, 0], layer(changed, adj)[0, 0])
        assert not torch.allclose(layer(h, adj)[0, 1], layer(changed, adj)[0, 1])


def test_permutation_equivariant():
    _, layer = vgnn_layer(4)
    h = torch.randn(2, 6, D)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    perm = torch.tensor([3, 0, 2, 1, 4, 5])
    with torch.no_grad():
        out = layer(h, complete_graph(mask))
        out_perm = layer(h[:, perm], complete_graph(mask[:, perm]))
    torch.testing.assert_close(out_perm, out[:, perm])


def test_residual_adds_input():
    _, plain = vgnn_layer(4)
    res = GATLayer(D, heads=4, residual=True)
    res.load_state_dict(plain.state_dict())
    h = torch.randn(2, 5, D)
    adj = complete_graph(torch.ones(2, 5, dtype=torch.bool))
    with torch.no_grad():
        torch.testing.assert_close(res(h, adj), h + plain(h, adj))


def test_padding_rows_have_finite_gradients():
    layer = GATLayer(D, heads=4, dropout=0.2)
    h = torch.randn(2, 6, D, requires_grad=True)
    mask = torch.tensor([[1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0]], dtype=torch.bool)
    out = layer(h, complete_graph(mask))
    assert torch.isfinite(out).all()
    (out * mask.unsqueeze(-1)).sum().backward()
    assert torch.isfinite(h.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in layer.parameters() if p.grad is not None)

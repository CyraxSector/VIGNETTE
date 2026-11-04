"""
Batched GAT layer and encoders of the VIGNETTE topic model on random tensors (no real patient data).
"""
import os

os.environ['VIGNETTE_DEVICE'] = 'cpu'

import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix

from model import GraphLayer
from topic_model import ENCODERS, Encoder, GATLayer, complete_graph, drop_tokens, pad, token_types, with_readout

D, N = 16, 20
VOCAB = [f'phe:{i}' for i in range(8)] + [f'lab:{i}' for i in range(6)] + [f'note:C{i:07d}' for i in range(6)]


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


# ---------- encoders

def encoder(kind, seed=0, knowledge=None, **kw):
    torch.manual_seed(seed)
    if kind == 'gat_knowledge' and knowledge is None:
        knowledge = np.ones((len(VOCAB), len(VOCAB)), bool)
    return Encoder(token_types(VOCAB), kind, dim=D, heads=2, layers=2, dropout=0.0, knowledge=knowledge, **kw).eval()


def random_patients(n=6, seed=0):
    rng = np.random.default_rng(seed)
    x = (rng.random((n, len(VOCAB))) < 0.3).astype(np.float32)
    x[0] = 0
    x[1] = 0
    x[1, 3] = 1
    return csr_matrix(x)


def test_token_types():
    types = token_types(['phe:401', 'note:C0011849', 'rx:insulin', 'hfrs:falls'])
    assert types.tolist() == [0, 1, 4, 3, 5]
    with pytest.raises(ValueError):
        token_types(['phe:401', 'icd:I10'])


def test_pad_round_trip():
    x = random_patients()
    tokens, mask = pad(x)
    assert tokens.shape == (x.shape[0], np.diff(x.indptr).max())
    for b in range(x.shape[0]):
        assert sorted((tokens[b][mask[b]] - 1).tolist()) == sorted(x[b].indices.tolist())
    assert not mask[0].any(), 'an empty patient has no tokens'
    tokens, mask = pad(csr_matrix((3, 5)))
    assert tokens.shape == (3, 1) and not mask.any()


def test_drop_tokens():
    torch.manual_seed(0)
    mask = torch.rand(2000, 40) < 0.5
    mask[:5] = False
    mask[5:10] = False
    mask[5:10, 7] = True
    keep = drop_tokens(mask, 0.25)
    assert not (keep & ~mask).any(), 'only real tokens can be kept'
    assert keep[5:10, 7].all(), 'a single-token patient keeps its token'
    assert (keep.any(1) == mask.any(1)).all(), 'no patient with tokens is emptied'
    assert abs(1 - keep.sum().item() / mask.sum().item() - 0.25) < 0.01
    assert torch.equal(drop_tokens(mask, 0.0), mask)
    assert not drop_tokens(mask, 1.0)[mask.any(1)].sum(1).ne(1).any(), 'rate 1 keeps exactly one token'


def test_readout_graph():
    mask = torch.tensor([[True, True, False]])
    adj = with_readout(complete_graph(mask), mask)
    expected = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0], [1, 1, 1, 0], [0, 0, 0, 0]], dtype=torch.bool)
    assert torch.equal(adj[0], expected)


def test_knowledge_graph():
    k = np.zeros((len(VOCAB), len(VOCAB)), bool)
    k[0, 2] = k[2, 0] = True
    enc = encoder('gat_knowledge', knowledge=k)
    tokens = torch.tensor([[1, 3, 4, 0]])
    adj = enc.graph(tokens, tokens > 0)[0]
    expected = torch.tensor([[1, 1, 1, 1, 0],
                             [1, 1, 1, 0, 0],
                             [1, 1, 1, 0, 0],
                             [1, 0, 0, 1, 0],
                             [0, 0, 0, 0, 0]], dtype=torch.bool)
    assert torch.equal(adj, expected), 'self, knowledge neighbours and readout only'


@pytest.mark.parametrize('kind', ENCODERS)
def test_encoder_invariant_to_order_and_padding(kind):
    enc = encoder(kind)
    tokens, mask = pad(random_patients())
    with torch.no_grad():
        out = enc(tokens, mask)
        perm = torch.randperm(tokens.shape[1], generator=torch.Generator().manual_seed(1))
        out_perm = enc(tokens[:, perm], mask[:, perm])
        extra = torch.zeros(tokens.shape[0], 5, dtype=torch.long)
        out_pad = enc(torch.cat([tokens, extra], 1), torch.cat([mask, extra > 0], 1))
    assert out.shape == (tokens.shape[0], D)
    assert torch.isfinite(out).all(), 'empty patients give finite output'
    torch.testing.assert_close(out_perm, out)
    torch.testing.assert_close(out_pad, out)
    torch.testing.assert_close(enc(tokens, mask), out, msg='inference is deterministic')


@pytest.mark.parametrize('kind', ENCODERS)
def test_patients_are_independent(kind):
    enc = encoder(kind)
    tokens, mask = pad(random_patients())
    with torch.no_grad():
        alone = enc(tokens[2:3], mask[2:3])
        together = enc(tokens, mask)[2:3]
    torch.testing.assert_close(alone, together)


def test_complete_knowledge_equals_gat():
    gat, know = encoder('gat'), encoder('gat_knowledge')
    know.load_state_dict({**gat.state_dict(), 'knowledge': know.knowledge})
    tokens, mask = pad(random_patients())
    with torch.no_grad():
        torch.testing.assert_close(know(tokens, mask), gat(tokens, mask))


def test_knowledge_edges_change_the_output():
    gat, know = encoder('gat'), encoder('gat_knowledge', knowledge=np.zeros((len(VOCAB), len(VOCAB)), bool))
    know.load_state_dict({**gat.state_dict(), 'knowledge': know.knowledge})
    tokens, mask = pad(random_patients())
    with torch.no_grad():
        assert not torch.allclose(know(tokens, mask)[2:], gat(tokens, mask)[2:])


def test_masking_only_in_training():
    enc = encoder('gat', mask_rate=0.5)
    tokens, mask = pad(random_patients(n=20))
    with torch.no_grad():
        ev = enc(tokens, mask)
        enc.train()
        tr = enc(tokens, mask)
    assert not torch.allclose(tr[2:], ev[2:])
    torch.testing.assert_close(tr[0], ev[0], msg='an empty patient is unaffected by masking')


@pytest.mark.parametrize('kind', ENCODERS)
def test_gradients_reach_embeddings(kind):
    enc = encoder(kind).train()
    tokens, mask = pad(random_patients())
    enc(tokens, mask).sum().backward()
    assert enc.embed.weight.grad[1:].abs().sum() > 0
    assert enc.embed.weight.grad[0].abs().sum() == 0, 'padding embedding is never updated'
    assert all(torch.isfinite(p.grad).all() for p in enc.parameters() if p.grad is not None)


def test_encoder_arguments_checked():
    with pytest.raises(ValueError):
        Encoder(token_types(VOCAB), 'transformer')
    with pytest.raises(ValueError):
        Encoder(token_types(VOCAB), 'gat_knowledge')
    with pytest.raises(ValueError):
        Encoder(token_types(VOCAB), 'gat', knowledge=np.ones((len(VOCAB), len(VOCAB)), bool))


def test_feed_forward_is_mlp_of_mean_embedding():
    enc = encoder('ff')
    tokens, mask = pad(random_patients())
    with torch.no_grad():
        out = enc(tokens, mask)
        for b in [1, 3]:
            t = tokens[b][mask[b]]
            mean = (enc.embed(t) + enc.type_embed(enc.types[t])).mean(0)
            torch.testing.assert_close(out[b], enc.mlp(mean))
        torch.testing.assert_close(out[0], enc.mlp(torch.zeros(D)), msg='an empty patient is the zero vector')

"""
Batched GAT layer, encoders, prior and decoders of the VIGNETTE topic model on random tensors (no real patient data).
"""
import os

os.environ['VIGNETTE_DEVICE'] = 'cpu'

import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix

from model import GraphLayer
from topic_model import (DECODERS, ENCODERS, Encoder, GATLayer, TopicModel, complete_graph, completion_score,
                         completion_split, dirichlet_laplace, drop_tokens, gaussian_kl, pad, token_types, with_readout)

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
    if kind in ('gat_knowledge', 'gat_knowledge_residual') and knowledge is None:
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


def test_complete_knowledge_residual_equals_gat_residual():
    res, know = encoder('gat_residual'), encoder('gat_knowledge_residual')
    know.load_state_dict({**res.state_dict(), 'knowledge': know.knowledge})
    tokens, mask = pad(random_patients())
    with torch.no_grad():
        torch.testing.assert_close(know(tokens, mask), res(tokens, mask))


def test_knowledge_residual_layers_add_input():
    k = np.random.default_rng(0).random((len(VOCAB), len(VOCAB))) < 0.3
    plain, res = encoder('gat_knowledge', knowledge=k | k.T), encoder('gat_knowledge_residual', knowledge=k | k.T)
    res.load_state_dict(plain.state_dict())
    tokens, mask = pad(random_patients())
    adj = res.graph(tokens, mask)
    assert torch.equal(adj, plain.graph(tokens, mask)), 'same knowledge graph'
    h = torch.randn(*adj.shape[:2], D)
    with torch.no_grad():
        for lr, lp in zip(res.layers, plain.layers):
            torch.testing.assert_close(lr(h, adj), h + lp(h, adj))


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
        Encoder(token_types(VOCAB), 'gat_knowledge_residual')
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


# ---------- prior, decoders and ELBO

T = 4


def topic_model(decoder='mixture', kind='gat', seed=0, **kw):
    enc = encoder(kind, seed=seed, **kw)
    torch.manual_seed(seed)
    return TopicModel(enc, len(VOCAB), T, dim=D, decoder=decoder).eval()


def test_dirichlet_laplace():
    mu, var = dirichlet_laplace(torch.full((5,), 0.2))
    torch.testing.assert_close(mu, torch.zeros(5))
    torch.testing.assert_close(var, torch.full((5,), 4.0), msg='symmetric alpha = 1/T gives variance T - 1')
    alpha = torch.tensor([0.5, 1.0, 2.0])
    mu, var = dirichlet_laplace(alpha)
    k = 3
    for i in range(k):
        assert abs(mu[i] - (alpha[i].log() - alpha.log().mean())) < 1e-6
        assert abs(var[i] - ((1 / alpha[i]) * (1 - 2 / k) + (1 / alpha).sum() / k ** 2)) < 1e-6


def test_gaussian_kl_matches_torch():
    mu, logvar = torch.randn(3, T), torch.randn(3, T)
    pm, pv = torch.randn(T), torch.rand(T) + 0.5
    q = torch.distributions.Normal(mu, (0.5 * logvar).exp())
    p = torch.distributions.Normal(pm, pv.sqrt())
    torch.testing.assert_close(gaussian_kl(mu, logvar, pm, pv), torch.distributions.kl_divergence(q, p).sum(-1))
    assert gaussian_kl(pm.expand(2, T), pv.log().expand(2, T), pm, pv).abs().max() < 1e-6


@pytest.mark.parametrize('decoder', DECODERS)
def test_theta_and_beta_are_distributions(decoder):
    m = topic_model(decoder)
    tokens, mask = pad(random_patients())
    theta = m.theta(tokens, mask)
    assert theta.shape == (tokens.shape[0], T) and torch.isfinite(theta).all()
    torch.testing.assert_close(theta.sum(1), torch.ones(tokens.shape[0]))
    assert m.beta.shape == (T, len(VOCAB))
    torch.testing.assert_close(m.beta.sum(1), torch.ones(T))
    with torch.no_grad():
        logp = m.token_log_probs(torch.randn(3, T))
    torch.testing.assert_close(logp.exp().sum(1), torch.ones(3), msg='p(w | theta) sums to 1 over the vocabulary')


def test_mixture_decoder_is_lda_likelihood():
    m = topic_model('mixture')
    z = torch.randn(3, T)
    with torch.no_grad():
        expected = (torch.softmax(z, 1) @ m.beta).log()
        torch.testing.assert_close(m.token_log_probs(z), expected)


def bn_eval(bn, x):
    return (x - bn.running_mean) / torch.sqrt(bn.running_var + bn.eps) * bn.weight + bn.bias


def prodlda_with_stats():
    # Non-trivial running statistics and shifts, so that the formulas below are actually exercised
    m = topic_model('prodlda')
    g = torch.Generator().manual_seed(5)
    for bn in [m.mu_bn, m.logvar_bn, m.logits_bn]:
        n = bn.num_features
        bn.running_mean.copy_(torch.randn(n, generator=g))
        bn.running_var.copy_(torch.rand(n, generator=g) + 0.5)
        bn.bias.data.copy_(torch.randn(n, generator=g))
    return m


def test_prodlda_decoder():
    m = prodlda_with_stats()
    z = torch.randn(3, T)
    with torch.no_grad():
        expected = torch.log_softmax(bn_eval(m.logits_bn, torch.softmax(z, 1) @ m.topic_logits), 1)
        torch.testing.assert_close(m.token_log_probs(z), expected)


def test_prodlda_posterior_is_batch_normalised():
    m = prodlda_with_stats()
    tokens, mask = pad(random_patients())
    with torch.no_grad():
        h = m.encoder(tokens, mask)
        mu, logvar = m.posterior(tokens, mask)
        torch.testing.assert_close(mu, bn_eval(m.mu_bn, m.mu(h)))
        torch.testing.assert_close(logvar, bn_eval(m.logvar_bn, m.logvar(h)))
        torch.testing.assert_close(m.theta(tokens, mask), torch.softmax(bn_eval(m.mu_bn, m.mu(h)), 1))


def test_prodlda_batchnorm_has_fixed_scale_and_learned_shift():
    m = topic_model('prodlda')
    for bn in [m.mu_bn, m.logvar_bn, m.logits_bn]:
        assert not bn.weight.requires_grad and torch.equal(bn.weight, torch.ones_like(bn.weight))
        assert bn.bias.requires_grad
    assert not hasattr(topic_model('mixture'), 'logits_bn'), 'the mixture decoder has no batch normalisation'


def test_prodlda_theta_dropout_only_in_training():
    m = prodlda_with_stats()
    z = torch.randn(4, T)
    with torch.no_grad():
        a, b = m.token_log_probs(z), m.token_log_probs(z)
        torch.testing.assert_close(a, b)
        m.train()
        m.logits_bn.eval()
        c = m.token_log_probs(z)
    assert not torch.allclose(a, c)
    assert m.theta_dropout.p == 0.2


def test_prodlda_patients_are_independent_at_inference():
    m = prodlda_with_stats()
    tokens, mask = pad(random_patients())
    torch.testing.assert_close(m.theta(tokens[2:3], mask[2:3]), m.theta(tokens, mask)[2:3])


@pytest.mark.parametrize('decoder', DECODERS)
def test_reconstruction_sums_over_the_patient_tokens(decoder):
    m = topic_model(decoder)
    x = random_patients()
    tokens, mask = pad(x)
    with torch.no_grad():
        recon, kl = m(tokens, mask)
        mu, logvar = m.posterior(tokens, mask)
        logp = m.token_log_probs(mu)
    for b in range(x.shape[0]):
        expected = -logp[b, x[b].indices].sum()
        torch.testing.assert_close(recon[b], expected)
    assert recon[0] == 0, 'an empty patient has no reconstruction term'
    torch.testing.assert_close(kl, gaussian_kl(mu, logvar, m.prior_mu, m.prior_var))
    assert (kl >= 0).all()


def test_masked_tokens_are_still_reconstructed():
    # With uniform topics every token costs log V whatever theta is, so the term counts the tokens reconstructed;
    # the encoder sees a single token per patient (mask_rate = 1) but all of them must be reconstructed
    m = topic_model('mixture', mask_rate=1.0).train()
    with torch.no_grad():
        m.topic_logits.zero_()
    tokens, mask = pad(random_patients())
    recon, _ = m(tokens, mask)
    torch.testing.assert_close(recon, mask.sum(1).float() * np.log(len(VOCAB)))


def test_sampling_only_in_training():
    m = topic_model()
    tokens, mask = pad(random_patients())
    with torch.no_grad():
        a, b = m(tokens, mask)[0], m(tokens, mask)[0]
        torch.testing.assert_close(a, b, msg='z = mu at inference')
        m.train()
        c = m(tokens, mask)[0]
    assert not torch.allclose(a[2:], c[2:])


@pytest.mark.parametrize('decoder', DECODERS)
def test_elbo_gradients(decoder):
    m = topic_model(decoder).train()
    tokens, mask = pad(random_patients())
    recon, kl = m(tokens, mask)
    (recon + kl).mean().backward()
    assert m.topic_logits.grad.abs().sum() > 0 and m.mu.weight.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_completion_split():
    torch.manual_seed(0)
    mask = torch.rand(500, 30) < 0.5
    mask[0], mask[1] = False, False
    mask[1, 4] = True
    hidden = completion_split(mask, 0.2, seed=7)
    n = mask.sum(1)
    assert not (hidden & ~mask).any()
    assert hidden[0].sum() == 0 and hidden[1].sum() == 0, 'patients with fewer than two tokens hide nothing'
    many = n >= 2
    assert (hidden[many].sum(1) >= 1).all() and ((mask & ~hidden)[many].sum(1) >= 1).all()
    assert torch.equal(hidden.sum(1)[many], (0.2 * n[many]).round().clamp(min=1).minimum(n[many] - 1).long())
    assert torch.equal(hidden, completion_split(mask, 0.2, seed=7)), 'the split is fixed by its seed'
    assert not torch.equal(hidden, completion_split(mask, 0.2, seed=8))


def test_completion_score():
    m = topic_model().train()
    x = random_patients(n=20)
    tokens, mask = pad(x)
    hidden = completion_split(mask, 0.3)
    score = completion_score(m, tokens, mask, hidden)
    assert m.training, 'the model mode is restored'
    m.eval()
    with torch.no_grad():
        mu, _ = m.posterior(tokens, mask & ~hidden)
        logp = m.token_log_probs(mu)
    expected = np.mean([v for b in range(20) for v in logp[b, tokens[b][hidden[b]] - 1].tolist()])
    assert abs(score - expected) < 1e-5
    assert score < 0


def test_completion_split_keeps_an_observed_token():
    mask = torch.zeros(3, 4, dtype=torch.bool)
    mask[0, :2] = True
    mask[1, :3] = True
    mask[2, :] = True
    hidden = completion_split(mask, 0.9)
    assert hidden.sum(1).tolist() == [1, 2, 3], 'at most n - 1 hidden even when frac * n rounds to n'


def test_mixture_prior_kl_matches_monte_carlo():
    # At inference q(k | S) is p(k | mu); the Gaussian terms are checked against sampling from q(z | S)
    from topic_model import MixturePriorModel
    torch.manual_seed(0)
    m = MixturePriorModel(encoder('gat'), len(VOCAB), 3, dim=D, latent_dim=4).eval()
    with torch.no_grad():
        m.pi_logits.copy_(torch.tensor([0.2, -0.3, 0.1]))
        m.log_vars.copy_(torch.randn(3, 4) * 0.3)
    mu, logvar = torch.randn(1, 4), torch.randn(1, 4) * 0.3
    m.posterior = lambda tokens, mask: (mu, logvar)
    _, kl = m(torch.ones(1, 1, dtype=torch.long), torch.ones(1, 1, dtype=torch.bool))
    q = torch.distributions.Normal(mu, (0.5 * logvar).exp())
    z = q.sample((400000,)).squeeze(1)
    gamma = torch.softmax(m.log_joint(mu), 1)
    log_pz = torch.distributions.Normal(m.means, (0.5 * m.log_vars).exp()).log_prob(z.unsqueeze(1)).sum(-1)
    log_pi = torch.log_softmax(m.pi_logits, 0)
    mc = q.log_prob(z).sum(1).mean() - (gamma * log_pz.mean(0)).sum() + (gamma * (gamma.log() - log_pi)).sum()
    assert abs(float(kl) - float(mc)) < 0.02

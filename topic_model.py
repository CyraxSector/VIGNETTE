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


TYPES = ['phe', 'lab', 'rx', 'note', 'hfrs', 'goc', 'dx']
ENCODERS = ['ff', 'gat', 'gat_residual', 'gat_knowledge', 'gat_knowledge_residual']
KNOWLEDGE = {'gat_knowledge', 'gat_knowledge_residual'}
RESIDUAL = {'gat_residual', 'gat_knowledge_residual'}


def token_types(vocab):
    # Type id per embedding index; index 0 is padding
    prefixes = [t.split(':', 1)[0] for t in vocab]
    unknown = sorted(set(prefixes) - set(TYPES))
    if unknown:
        raise ValueError(f'unknown token types: {unknown}')
    return torch.tensor([0] + [TYPES.index(p) + 1 for p in prefixes])


def pad(x):
    # Rows of a binary CSR matrix -> B x L token indices (vocabulary index + 1; 0 is padding) and mask
    lengths = np.diff(x.indptr)
    tokens = torch.zeros(x.shape[0], max(int(lengths.max(initial=0)), 1), dtype=torch.long)
    for b in range(x.shape[0]):
        row = x.indices[x.indptr[b]:x.indptr[b + 1]]
        tokens[b, :len(row)] = torch.from_numpy(row.astype(np.int64)) + 1
    return tokens, tokens > 0


def drop_tokens(mask, rate):
    # Hide each token with probability `rate`, keeping at least one token for every patient that has any
    keep = mask & (torch.rand(mask.shape, device=mask.device) >= rate)
    empty = mask.any(1) & ~keep.any(1)
    if empty.any():
        r = torch.rand(mask.shape, device=mask.device).masked_fill(~mask, -1.0)
        keep[empty, r[empty].argmax(1)] = True
    return keep


def with_readout(adj, mask):
    # Prepend the readout node at position 0: it attends to every token and every token attends to it
    b, l = mask.shape
    full = torch.zeros(b, l + 1, l + 1, dtype=torch.bool, device=mask.device)
    full[:, 1:, 1:] = adj
    full[:, 0, 0] = True
    full[:, 0, 1:] = mask
    full[:, 1:, 0] = mask
    return full


class Encoder(nn.Module):
    def __init__(self, types, kind='gat', dim=128, heads=4, layers=2, dropout=0.1, alpha=0.1, mask_rate=0.0,
                 knowledge=None):
        super().__init__()
        if kind not in ENCODERS:
            raise ValueError(f'unknown encoder: {kind}')
        if (kind in KNOWLEDGE) != (knowledge is not None):
            raise ValueError('knowledge edges are required for the knowledge-edge GATs and used only there')
        self.kind, self.mask_rate = kind, mask_rate
        self.register_buffer('types', types)
        self.embed = nn.Embedding(len(types), dim, padding_idx=0)
        self.type_embed = nn.Embedding(len(TYPES) + 1, dim, padding_idx=0)
        if kind == 'ff':
            self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim, dim))
        else:
            self.readout = nn.Parameter(torch.empty(dim))
            nn.init.normal_(self.readout, std=dim ** -0.5)
            self.layers = nn.ModuleList([GATLayer(dim, heads, dropout, alpha, residual=kind in RESIDUAL)
                                         for _ in range(layers)])
        if knowledge is not None:
            pad_k = torch.zeros(len(types), len(types), dtype=torch.bool)
            pad_k[1:, 1:] = torch.as_tensor(knowledge, dtype=torch.bool)
            self.register_buffer('knowledge', pad_k)

    def graph(self, tokens, mask):
        adj = complete_graph(mask)
        if self.kind in KNOWLEDGE:
            eye = torch.eye(mask.shape[1], dtype=torch.bool, device=mask.device)
            adj = adj & (self.knowledge[tokens.unsqueeze(2), tokens.unsqueeze(1)] | eye)
        return with_readout(adj, mask)

    def forward(self, tokens, mask):
        if self.training and self.mask_rate > 0:
            mask = drop_tokens(mask, self.mask_rate)
        tokens = tokens * mask
        h = self.embed(tokens) + self.type_embed(self.types[tokens])
        if self.kind == 'ff':
            m = mask.unsqueeze(-1).float()
            return self.mlp((h * m).sum(1) / m.sum(1).clamp(min=1.0))
        h = torch.cat([self.readout.expand(h.shape[0], 1, -1), h], dim=1)
        adj = self.graph(tokens, mask)
        for layer in self.layers:
            h = layer(h, adj)
        return h[:, 0]


DECODERS = ['mixture', 'prodlda']


def dirichlet_laplace(alpha):
    # Logistic-normal approximation of Dirichlet(alpha) in the softmax basis (Srivastava & Sutton, 2017)
    alpha = torch.as_tensor(alpha, dtype=torch.float32)
    k = len(alpha)
    mu = alpha.log() - alpha.log().mean()
    var = (1.0 / alpha) * (1 - 2.0 / k) + (1.0 / alpha).sum() / k ** 2
    return mu, var


def gaussian_kl(mu, logvar, prior_mu, prior_var):
    # KL(N(mu, diag exp(logvar)) || N(prior_mu, diag prior_var)), one value per row
    return 0.5 * ((logvar.exp() + (mu - prior_mu) ** 2) / prior_var - 1 + prior_var.log() - logvar).sum(-1)


def shift_only_batchnorm(n):
    # Batch normalization with the scale fixed at 1
    bn = nn.BatchNorm1d(n)
    bn.weight.requires_grad_(False)
    return bn


class TopicModel(nn.Module):
    """
    Logistic-normal prior with alpha = 1/T, amortised Gaussian posterior, and either a mixture (LDA) decoder or
    ProdLDA as in Srivastava & Sutton (2017).
    """
    def __init__(self, encoder, n_tokens, n_topics, dim=128, decoder='prodlda', theta_dropout=0.2):
        super().__init__()
        if decoder not in DECODERS:
            raise ValueError(f'unknown decoder: {decoder}')
        self.encoder, self.decoder, self.t = encoder, decoder, n_topics
        self.mu = nn.Linear(dim, n_topics)
        self.logvar = nn.Linear(dim, n_topics)
        self.topic_logits = nn.Parameter(torch.randn(n_topics, n_tokens) * 0.01)
        if decoder == 'prodlda':
            self.mu_bn, self.logvar_bn = shift_only_batchnorm(n_topics), shift_only_batchnorm(n_topics)
            self.logits_bn = shift_only_batchnorm(n_tokens)
            self.theta_dropout = nn.Dropout(theta_dropout)
        prior_mu, prior_var = dirichlet_laplace(torch.full((n_topics,), 1.0 / n_topics))
        self.register_buffer('prior_mu', prior_mu)
        self.register_buffer('prior_var', prior_var)

    def posterior(self, tokens, mask):
        h = self.encoder(tokens, mask)
        if self.decoder == 'prodlda':
            return self.mu_bn(self.mu(h)), self.logvar_bn(self.logvar(h))
        return self.mu(h), self.logvar(h)

    def token_log_probs(self, z):
        # B x V: log p(w | theta) for every vocabulary token
        if self.decoder == 'mixture':
            log_beta = F.log_softmax(self.topic_logits, dim=1)
            return torch.logsumexp(F.log_softmax(z, dim=1).unsqueeze(2) + log_beta.unsqueeze(0), dim=1)
        return F.log_softmax(self.logits_bn(self.theta_dropout(F.softmax(z, dim=1)) @ self.topic_logits), dim=1)

    def forward(self, tokens, mask):
        # Per-patient reconstruction of every token in the set (masked ones included) and KL to the prior
        mu, logvar = self.posterior(tokens, mask)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if self.training else mu
        logp = self.token_log_probs(z).gather(1, (tokens - 1).clamp(min=0))
        recon = -(logp * mask).sum(1)
        return recon, gaussian_kl(mu, logvar, self.prior_mu, self.prior_var)

    @torch.no_grad()
    def theta(self, tokens, mask):
        return F.softmax(self.posterior(tokens, mask)[0], dim=1)

    @property
    def beta(self):
        # Topic t is the decoder output for a patient entirely in topic t. For ProdLDA that includes the batch
        # normalisation of the logits (running statistics), without which the rows of B are not distributions over tokens
        with torch.no_grad():
            if self.decoder == 'prodlda':
                bn = self.logits_bn
                logits = F.batch_norm(self.topic_logits, bn.running_mean, bn.running_var, bn.weight, bn.bias,
                                      training=False, eps=bn.eps)
                return F.softmax(logits, dim=1)
            return F.softmax(self.topic_logits, dim=1)


class MixturePriorModel(nn.Module):
    """
    VaDE (Jiang et al., 2017): z in R^d with prior sum_k pi_k N(m_k, diag s_k^2), K = T, and p(w | z) = softmax(Wz + c).
    Theta is the responsibilities q(k | S); beta_k is the decoder output at m_k.
    """
    def __init__(self, encoder, n_tokens, n_topics, dim=128, latent_dim=16):
        super().__init__()
        self.encoder, self.t = encoder, n_topics
        self.mu = nn.Linear(dim, latent_dim)
        self.logvar = nn.Linear(dim, latent_dim)
        self.out = nn.Linear(latent_dim, n_tokens)
        self.pi_logits = nn.Parameter(torch.zeros(n_topics))
        self.means = nn.Parameter(torch.randn(n_topics, latent_dim))
        self.log_vars = nn.Parameter(torch.zeros(n_topics, latent_dim))

    def posterior(self, tokens, mask):
        h = self.encoder(tokens, mask)
        return self.mu(h), self.logvar(h)

    def token_log_probs(self, z):
        return F.log_softmax(self.out(z), dim=1)

    def log_joint(self, z):
        # B x K: log pi_k + log N(z; m_k, s_k^2)
        d = (z.unsqueeze(1) - self.means) ** 2 / self.log_vars.exp() + self.log_vars + np.log(2 * np.pi)
        return F.log_softmax(self.pi_logits, 0) - 0.5 * d.sum(-1)

    def forward(self, tokens, mask):
        mu, logvar = self.posterior(tokens, mask)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if self.training else mu
        logp = self.token_log_probs(z).gather(1, (tokens - 1).clamp(min=0))
        recon = -(logp * mask).sum(1)
        gamma = F.softmax(self.log_joint(z), dim=1)
        var = logvar.exp().unsqueeze(1)
        cross = 0.5 * (gamma * ((var + (mu.unsqueeze(1) - self.means) ** 2) / self.log_vars.exp() + self.log_vars
                                + np.log(2 * np.pi)).sum(-1)).sum(1)
        entropy_z = 0.5 * (logvar + 1 + np.log(2 * np.pi)).sum(1)
        kl_k = (gamma * (gamma.clamp(min=1e-10).log() - F.log_softmax(self.pi_logits, 0))).sum(1)
        return recon, cross - entropy_z + kl_k

    def pretrain_loss(self, tokens, mask):
        # Autoencoder on the posterior mean, before the prior is initialised (VaDE pretraining)
        logp = self.token_log_probs(self.posterior(tokens, mask)[0]).gather(1, (tokens - 1).clamp(min=0))
        return -(logp * mask).sum(1)

    @torch.no_grad()
    def init_prior(self, mu, seed=0):
        from sklearn.mixture import GaussianMixture
        gmm = GaussianMixture(self.t, covariance_type='diag', n_init=10, random_state=seed).fit(mu)
        self.pi_logits.copy_(torch.as_tensor(np.log(gmm.weights_), dtype=torch.float32))
        self.means.copy_(torch.as_tensor(gmm.means_, dtype=torch.float32))
        self.log_vars.copy_(torch.as_tensor(np.log(gmm.covariances_), dtype=torch.float32))

    @torch.no_grad()
    def theta(self, tokens, mask):
        return F.softmax(self.log_joint(self.posterior(tokens, mask)[0]), dim=1)

    @property
    def beta(self):
        with torch.no_grad():
            return F.softmax(self.out(self.means), dim=1)


def completion_split(mask, frac=0.2, seed=0):
    # Fixed hidden subset per patient: round(frac * n) tokens, at least one hidden and one observed when n >= 2
    g = torch.Generator().manual_seed(seed)
    r = torch.rand(mask.shape, generator=g).masked_fill(~mask.cpu(), 2.0)
    n = mask.sum(1).cpu()
    k = torch.where(n >= 2, (frac * n).round().clamp(min=1).long().minimum(n - 1), torch.zeros_like(n))
    rank = r.argsort(1).argsort(1)
    return (rank < k.unsqueeze(1)).to(mask.device) & mask


@torch.no_grad()
def completion_score(model, tokens, mask, hidden):
    # Mean log p(w | theta) over hidden tokens, theta inferred from the observed ones (design note 3.5)
    was = model.training
    model.eval()
    mu, _ = model.posterior(tokens, mask & ~hidden)
    logp = model.token_log_probs(mu).gather(1, (tokens - 1).clamp(min=0))
    model.train(was)
    return float((logp * hidden).sum() / hidden.sum())

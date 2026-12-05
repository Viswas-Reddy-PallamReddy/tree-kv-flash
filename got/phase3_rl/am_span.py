"""Compaction of one contiguous span of a prefilled KV cache (Phase 3 go/no-go). Used by fidelity.py and selftest_am.py.

The cache of a prefix is edited only inside the span [s0, s1); every other entry is kept bit-for-bit.
  * Keys are cached after RoPE. Compact keys are always *selected original keys*, so each keeps its own rotation and
    its relative distance to every later query is exact. Values and beta carry no position.
  * Positions are never renumbered: tokens after the edit keep their logical positions (a position gap is left), so
    later forwards pass position_ids explicitly. The only exception is the `reindex` ablation, which re-rotates the
    compact and post-span keys so that positions become contiguous (RoPERelay-style).
  * beta (one additive logit bias per compact key) is injected by overriding transformers' "sdpa" attention function
    while STATE["on"] is set; the override builds its own causal mask over the physical cache.
Fitting (key selection, beta by NNLS, values by least squares) uses the Attention Matching algorithms of
Zweiger et al., "Fast KV Compaction via Attention Matching" (arXiv 2602.16284; github.com/adamzweiger/compaction,
MIT licence), imported from a clone of that repository (see load_am).
"""
import importlib
import inspect
import math
import sys

import torch
import torch.nn.functional as F

STATE = {"on": False, "bias": None}       # bias: {layer: float tensor [KV, prefix length]} or None


# ----------------------------------------------------------------------------------------------- attention with beta
def install_attention():
    """Route the model's sdpa attention through am_sdpa (a no-op passthrough unless STATE["on"])."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    orig = ALL_ATTENTION_FUNCTIONS["sdpa"]
    if getattr(orig, "_am_span", False):
        return

    def am_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kw):
        if not STATE["on"]:
            return orig(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                        is_causal=is_causal, **kw)
        B, H, q, D = query.shape
        KV, k = key.shape[1], key.shape[2]
        G = H // KV
        dev = query.device
        i = torch.arange(q, device=dev)
        j = torch.arange(k, device=dev)
        mask = torch.zeros(H, q, k, dtype=query.dtype, device=dev)
        mask.masked_fill_((j[None, :] > (k - q + i)[:, None])[None], float("-inf"))   # all cache visible, causal chunk
        b = STATE["bias"].get(module.layer_idx) if STATE["bias"] else None
        if b is not None:
            mask[:, :, :b.shape[1]] += b.to(dev, query.dtype).repeat_interleave(G, 0)[:, None, :]
        # GQA without copying K/V G times: query heads g*G..g*G+G-1 share KV head g, so fold them into the query
        # length of that KV head ([B, H, q, D] -> [B, KV, G*q, D]); the mask rows fold the same way. Exact.
        out = F.scaled_dot_product_attention(query.reshape(B, KV, G * q, D), key, value,
                                             attn_mask=mask.reshape(KV, G * q, k)[None], scale=scaling)
        return out.reshape(B, H, q, D).transpose(1, 2).contiguous(), None   # GPU kernels may return non-contiguous

    am_sdpa._am_span = True
    try:
        from transformers import AttentionInterface        # transformers >= 4.51
        AttentionInterface.register("sdpa", am_sdpa)
    except ImportError:                                     # 4.48-4.50: a plain dict
        ALL_ATTENTION_FUNCTIONS["sdpa"] = am_sdpa


# ----------------------------------------------------------------------------------------------- caches
def keys_of(cache, layer):
    return cache.layers[layer].keys if hasattr(cache, "layers") else cache.key_cache[layer]


def values_of(cache, layer):
    return cache.layers[layer].values if hasattr(cache, "layers") else cache.value_cache[layer]


def make_cache(kv, batch=1):
    """DynamicCache holding the given per-layer (K, V) [1, KV, T, D]; later updates concatenate, never in place."""
    from transformers import DynamicCache
    c = DynamicCache()
    for l, (k, v) in enumerate(kv):
        if batch > 1:
            k, v = k.expand(batch, -1, -1, -1).contiguous(), v.expand(batch, -1, -1, -1).contiguous()
        c.update(k, v, l)
    return c


def _fwd(model, **kw):
    """Forward that skips full-vocabulary logits when only the cache is needed. Never retried: a failed forward may
    already have appended to the cache."""
    if not hasattr(model, "_am_keep_kw"):
        params = inspect.signature(model.forward).parameters
        model._am_keep_kw = next((k for k in ("logits_to_keep", "num_logits_to_keep") if k in params), None)
    if model._am_keep_kw:
        kw[model._am_keep_kw] = 1
    return model(**kw)


@torch.no_grad()
def prefill(model, ids, chunk, capture=None, pos0=0):
    """Prefill ids (a list) chunk by chunk; returns [(K, V)] per layer. capture: QCapture or None."""
    from transformers import DynamicCache
    dev = model.get_input_embeddings().weight.device
    x = torch.tensor([ids], device=dev)
    cache = DynamicCache()
    for s in range(0, len(ids), chunk):
        n = x[:, s:s + chunk].shape[1]
        pos = torch.arange(pos0 + s, pos0 + s + n, device=dev)
        if capture is not None:
            capture.pos = pos
        _fwd(model, input_ids=x[:, s:s + chunk], past_key_values=cache, use_cache=True, position_ids=pos[None])
    L = model.config.num_hidden_layers
    return [(keys_of(cache, l), values_of(cache, l)) for l in range(L)]


@torch.no_grad()
def extend(model, kv, bias, ids, pos0, chunk, capture=None, want_logits=True):
    """Teacher-force ids on top of an (edited) prefix cache. pos0 = logical position of ids[0].
    Yields log-probs [n, vocab] (float32) per chunk, or None when want_logits is False."""
    dev = model.get_input_embeddings().weight.device
    cache = make_cache(kv)
    Lc = kv[0][0].shape[2]
    x = torch.tensor([ids], device=dev)
    STATE.update(on=True, bias=bias)
    try:
        for s in range(0, len(ids), chunk):
            xi = x[:, s:s + chunk]
            n = xi.shape[1]
            pos = torch.arange(pos0 + s, pos0 + s + n, device=dev)
            if capture is not None:
                capture.pos = pos
            kw = dict(input_ids=xi, past_key_values=cache, use_cache=True, position_ids=pos[None],
                      cache_position=torch.arange(Lc + s, Lc + s + n, device=dev))
            if want_logits:
                yield model(**kw).logits[0].float().log_softmax(-1)
            else:
                _fwd(model, **kw)
                yield None
    finally:
        STATE.update(on=False, bias=None)


# ----------------------------------------------------------------------------------------------- queries and RoPE
class Rope:
    def __init__(self, model):
        layers = model.model.layers
        self.rotary = getattr(model.model, "rotary_emb", None) or layers[0].self_attn.rotary_emb
        self.apply = importlib.import_module(type(layers[0].self_attn).__module__).apply_rotary_pos_emb

    def __call__(self, x, pos, dev):
        """Rotate x [H, n, D] (pre-RoPE, or post-RoPE for a relative shift) by the angles of positions pos [n]."""
        rdev = self.rotary.inv_freq.device
        x = x.float()
        cos, sin = self.rotary(x[None].to(rdev), pos[None].to(rdev))
        y, _ = self.apply(x[None].to(dev), x[None].to(dev), cos.to(dev).float(), sin.to(dev).float())
        return y[0]


class QCapture:
    """q_proj hooks keeping pre-RoPE queries (after q_norm if the model has one) at logical positions in [lo, hi)."""

    def __init__(self, model, lo, hi):
        cfg = model.config
        self.H = cfg.num_attention_heads
        self.D = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.H
        self.lo, self.hi = lo, hi
        self.pos = None
        self.q = {l: [] for l in range(cfg.num_hidden_layers)}
        self.p = []
        self.handles = [layer.self_attn.q_proj.register_forward_hook(self._hook(l, layer.self_attn))
                        for l, layer in enumerate(model.model.layers)]

    def _hook(self, l, att):
        def f(mod, inp, out):
            sel = (self.pos >= self.lo) & (self.pos < self.hi)
            if not bool(sel.any()):
                return
            q = out[0].detach().view(out.shape[1], self.H, self.D)
            if hasattr(att, "q_norm"):
                q = att.q_norm(q)
            self.q[l].append(q[sel.to(q.device)].transpose(0, 1).half().cpu())        # [H, n_sel, D]
            if l == 0:
                self.p.append(self.pos[sel].cpu())
        return f

    def remove(self):
        for h in self.handles:
            h.remove()

    def get(self, l):
        """(pre-RoPE queries [H, n, D] fp16 on CPU, logical positions [n])."""
        return torch.cat(self.q[l], 1), torch.cat(self.p)


# ----------------------------------------------------------------------------------------------- fitting
_AM = {}


def load_am(repo):
    """Import the Attention Matching algorithms from a clone of github.com/adamzweiger/compaction."""
    if not _AM:
        sys.path.insert(0, str(repo))
        from compaction.algorithms import HighestAttentionKeysCompaction, OMPCompaction
        from compaction.algorithms.omp import DEFAULT_PROGRESSIVE_SCHEDULE
        _AM.update(hak=HighestAttentionKeysCompaction, omp=OMPCompaction, sched=DEFAULT_PROGRESSIVE_SCHEDULE)
    return _AM


def make_algorithm(name, ridge=0.0):
    """The paper's best settings: highest-attention keys (RMS score, beta in [e^-3, e^3]) or OMP (beta <= e^7).
    The repo's default C2 solver ('lstsq') ignores c2_ridge_lambda, so any ridge > 0 switches to 'cholesky'."""
    def c2(lam):
        return dict(c2_method="lsq", c2_ridge_lambda=lam, c2_solver="cholesky" if lam > 0 else "lstsq")
    if name == "hak":
        return _AM["hak"](score_method="rms", nnls_iters=2, nnls_lower_bound=math.exp(-3),
                          nnls_upper_bound=math.exp(3), **c2(ridge))
    if name == "omp":                                     # unregularised OMP refits overflowed fp16 in runs 1-2: ridge 1e-3
        return _AM["omp"](nnls_iters=0, nnls_upper_bound=math.exp(7), progressive_schedule=_AM["sched"],
                          **c2(ridge or 1e-3))
    raise ValueError(name)


def group_queries(Q, g, G, max_q, seed=0):
    """Queries of the G heads that share KV head g, flattened to [n, D] and subsampled to at most max_q rows."""
    q = Q[g * G:(g + 1) * G].reshape(-1, Q.shape[-1])
    if q.shape[0] > max_q:
        gen = torch.Generator().manual_seed(seed * 1000 + g)
        q = q[torch.randperm(q.shape[0], generator=gen)[:max_q].to(q.device)]
    return q


def fit_span(K, V, Q, s0, s1, m, how, algo=None, max_q=4096):
    """One layer. K, V [1, KV, T, D] (post-RoPE keys); Q [H, n, D] post-RoPE fit queries on K's device (may be None
    for keepends). Returns (C1 [KV, m, D], beta [KV, m] or None, C2 [KV, m, D], idx [KV, m] span-relative)."""
    KV, D = K.shape[1], K.shape[-1]
    n = s1 - s0
    Ks, Vs = K[0, :, s0:s1].float(), V[0, :, s0:s1].float()
    if how == "keepends":
        a = (m + 1) // 2
        idx = torch.cat([torch.arange(a), torch.arange(n - (m - a), n)]).to(K.device)
        idx = idx[None].expand(KV, -1)
        return Ks.gather(1, idx[..., None].expand(-1, -1, D)), None, Vs.gather(1, idx[..., None].expand(-1, -1, D)), idx
    G = Q.shape[0] // KV
    C1s, Bs, C2s, Is = [], [], [], []
    for g in range(KV):
        q = group_queries(Q, g, G, max_q).float()
        if how == "topmass":                                  # SnapKV/H2O-style: most attended keys, no beta, no refit
            p = (q @ Ks[g].T * D ** -0.5).softmax(-1).mean(0)
            idx = torch.topk(p, m).indices.sort().values
            C1s.append(Ks[g][idx]); Bs.append(None); C2s.append(Vs[g][idx]); Is.append(idx)
            continue
        C1, beta, C2, idx = algo.compute_compacted_cache(Ks[g], Vs[g], q, m)
        lim = torch.finfo(K.dtype).max / 4                # refit values must survive the cast to the cache dtype
        if not (C2.isfinite().all() and C2.abs().max() < lim):
            raise FloatingPointError(f"value refit out of range for {K.dtype}: max |C2| = {C2.abs().max():.3g}")
        idx = torch.as_tensor(idx, device=K.device)
        order = idx.argsort()
        C1s.append(C1[order]); Bs.append(beta.float()[order]); C2s.append(C2.float()[order]); Is.append(idx[order])
    beta = None if Bs[0] is None else torch.stack(Bs)
    return torch.stack(C1s), beta, torch.stack(C2s), torch.stack(Is)


def splice(kv, s0, s1, parts):
    """Replace [s0, s1) in every layer by parts[l] = (C1, beta, C2) (C1 None = drop). Returns (kv, bias)."""
    new, bias = [], {}
    for l, (K, V) in enumerate(kv):
        C1, beta, C2 = parts[l][:3]
        if C1 is None:
            Kn = torch.cat([K[:, :, :s0], K[:, :, s1:]], 2)
            Vn = torch.cat([V[:, :, :s0], V[:, :, s1:]], 2)
        else:
            Kn = torch.cat([K[:, :, :s0], C1[None].to(K.dtype), K[:, :, s1:]], 2)
            Vn = torch.cat([V[:, :, :s0], C2[None].to(V.dtype), V[:, :, s1:]], 2)
            if beta is not None:
                b = torch.zeros(K.shape[1], Kn.shape[2], device=K.device)
                b[:, s0:s0 + C1.shape[1]] = beta
                bias[l] = b
        new.append((Kn, Vn))
    return new, (bias or None)


def reindex(kv, s0, s1, parts, rope):
    """Ablation: like splice, but compact keys are re-rotated to positions s0..s0+m-1 and post-span keys are shifted
    back by n - m, so the cache has contiguous positions. Continuation positions must then start at T - (n - m)."""
    shifted = []
    for l, (K, V) in enumerate(kv):
        C1, beta, C2, idx = parts[l]
        m, n = C1.shape[1], s1 - s0
        rot = torch.stack([rope(C1[g][None], torch.arange(m, device=idx.device) - idx[g], K.device)[0]
                           for g in range(C1.shape[0])])                                    # key i: idx[i] -> i
        post = K[0, :, s1:]
        post = rope(post, torch.full((post.shape[1],), -(n - m), device=K.device), K.device) if post.shape[1] else post
        Kr = torch.cat([K[:, :, :s1], post[None].to(K.dtype)], 2)
        shifted.append((Kr, V, (rot, beta, C2, idx)))
    return splice([(k, v) for k, v, _ in shifted], s0, s1, [p for _, _, p in shifted])

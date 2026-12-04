"""Stages 2 & 3 — Patch encoder/decoder, vector quantisation, VQ-VAE training.

Image (B,S,S,3) --patchify--> (B,h,w,p*p*3) --encoder--> z (B,h,w,D)
     --nearest codebook entry--> indices (B,h,w)   <- the discrete "image tokens"
     --codebook lookup--> z_q --decoder--> (B,h,w,p*p*3) --unpatchify--> image

The encoder and decoder work on the grid of patches. Each residual block mixes
information between neighbouring patches with a 3x3 convolution over that
grid, so a token can depend on its surroundings, not only its own pixels.

Codebook learning uses exponential moving averages (EMA, as in VQ-VAE-2)
rather than a codebook loss, plus dead-code restarts. Unused codes are
re-seeded from encoder outputs that are badly quantised right now. The
classic failure here is codebook collapse, where a handful of codes do all
the work. Restarts are the cheapest reliable fix.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from . import nn


# ----------------------------------------------------------- patchify ----- #
def patchify(x, p):
    B, H, W, C = x.shape
    x = x.reshape(B, H // p, p, W // p, p, C).transpose(0, 1, 3, 2, 4, 5)
    return x.reshape(B, H // p, W // p, p * p * C)


def unpatchify(x, p, C=3):
    B, h, w, _ = x.shape
    x = x.reshape(B, h, w, p, p, C).transpose(0, 1, 3, 2, 4, 5)
    return x.reshape(B, h * p, w * p, C)


# ------------------------------------------------------ encoder/decoder --- #
def _resblock_init(key, d):
    k1, k2 = jax.random.split(key)
    return {"ln": nn.layernorm_init(d), "conv": nn.conv_init(k1, 3, d, d),
            "out": nn.dense_init(k2, d, d, scale=0.5)}


def _resblock(p, h):
    y = nn.conv2d(p["conv"], nn.layernorm(p["ln"], h))
    return h + nn.dense(p["out"], jax.nn.gelu(y))


def init_vqvae(key, cfg):
    p, hid, D, nb = cfg["patch"], cfg["hidden"], cfg["latent_dim"], cfg["n_blocks"]
    pd = p * p * 3
    ks = iter(jax.random.split(key, 6 + 2 * nb))
    enc = {"in": nn.dense_init(next(ks), pd, hid),
           "blocks": [_resblock_init(next(ks), hid) for _ in range(nb)],
           "ln": nn.layernorm_init(hid), "out": nn.dense_init(next(ks), hid, D)}
    dec = {"in": nn.dense_init(next(ks), D, hid),
           "blocks": [_resblock_init(next(ks), hid) for _ in range(nb)],
           "ln": nn.layernorm_init(hid), "out": nn.dense_init(next(ks), hid, pd)}
    return {"enc": enc, "dec": dec}


def encode(params, x, patch):
    """x in [0,1] -> continuous latents z (B,h,w,D)."""
    e = params["enc"]
    h = nn.dense(e["in"], patchify(x * 2 - 1, patch))
    for b in e["blocks"]:
        h = _resblock(b, h)
    return nn.dense(e["out"], nn.layernorm(e["ln"], h))


def decode(params, z, patch):
    """latents (B,h,w,D) -> image in roughly [0,1]."""
    d = params["dec"]
    h = nn.dense(d["in"], z)
    for b in d["blocks"]:
        h = _resblock(b, h)
    out = nn.dense(d["out"], nn.layernorm(d["ln"], h))
    return (unpatchify(out, patch) + 1) / 2


# ------------------------------------------------------- quantiser -------- #
def quantize(z, codebook):
    """Nearest-neighbour lookup. Returns (z_q, indices)."""
    flat = z.reshape(-1, z.shape[-1])
    d = (jnp.sum(flat**2, 1, keepdims=True) - 2 * flat @ codebook.T
         + jnp.sum(codebook**2, 1)[None])
    idx = jnp.argmin(d, axis=1)
    return codebook[idx].reshape(z.shape), idx.reshape(z.shape[:-1])


def init_vq_state(key, latents, K):
    """Data-dependent init: codebook = K random encoder outputs."""
    flat = latents.reshape(-1, latents.shape[-1])
    cb = flat[jax.random.choice(key, flat.shape[0], (K,), replace=False)]
    return {"codebook": cb, "ema_count": jnp.ones((K,)), "ema_sum": cb.copy()}


def ema_update(state, z, idx, key, decay, do_restart, dead_thresh):
    K, D = state["codebook"].shape
    flat, idx = z.reshape(-1, D), idx.reshape(-1)
    onehot = jax.nn.one_hot(idx, K)
    count = decay * state["ema_count"] + (1 - decay) * onehot.sum(0)
    ssum = decay * state["ema_sum"] + (1 - decay) * onehot.T @ flat
    n = count.sum()
    smoothed = (count + 1e-5) / (n + K * 1e-5) * n          # Laplace smoothing
    cb = ssum / smoothed[:, None]

    # Dead-code restart: re-seed rarely used codes from latents that the
    # current codebook quantises worst (sampling proportional to error).
    err = jnp.sum((flat - state["codebook"][idx]) ** 2, 1) + 1e-8
    cand = flat[jax.random.choice(key, flat.shape[0], (K,), p=err / err.sum())]
    dead = (count < dead_thresh) & do_restart
    cb = jnp.where(dead[:, None], cand, cb)
    ssum = jnp.where(dead[:, None], cand, ssum)
    count = jnp.where(dead, 1.0, count)
    return {"codebook": cb, "ema_count": count, "ema_sum": ssum}, dead.sum()


# --------------------------------------------------------- training ------- #
def make_train_step(cfg):
    patch, beta = cfg["patch"], cfg["beta"]

    def loss_fn(params, codebook, x):
        z = encode(params, x, patch)
        zq, idx = quantize(z, codebook)
        z_st = z + jax.lax.stop_gradient(zq - z)         # straight-through estimator
        xr = decode(params, z_st, patch)
        rec = jnp.mean((xr - x) ** 2)
        commit = jnp.mean((z - jax.lax.stop_gradient(zq)) ** 2)
        return rec + beta * commit, (rec, commit, z, idx)

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def step(params, opt, vq, x, key, it, do_restart):
        (loss, (rec, commit, z, idx)), g = jax.value_and_grad(loss_fn, has_aux=True)(
            params, vq["codebook"], x)
        g, gnorm = nn.clip_by_global_norm(g, 1.0)
        lr = nn.warmup_cosine(it, cfg["lr"], cfg["warmup"], cfg["steps"])
        params, opt = nn.adamw_update(params, g, opt, lr)
        vq, n_dead = ema_update(vq, z, idx, key, cfg["ema_decay"], do_restart,
                                cfg["dead_thresh"])
        K = vq["codebook"].shape[0]
        probs = jnp.bincount(idx.reshape(-1), length=K) / idx.size
        perplexity = jnp.exp(-jnp.sum(probs * jnp.log(probs + 1e-10)))
        return params, opt, vq, {"loss": loss, "rec": rec, "commit": commit,
                                 "perplexity": perplexity, "restarted": n_dead}

    return step


@partial(jax.jit, static_argnums=(3,))
def _encode_codes(params, codebook, x, patch):
    return quantize(encode(params, x, patch), codebook)[1]


def tokenize_images(params, vq, images, patch, batch=512):
    """Images -> code indices (N, h*w), raster order."""
    out = [_encode_codes(params, vq["codebook"], jnp.asarray(images[i:i + batch]), patch)
           for i in range(0, len(images), batch)]
    idx = jnp.concatenate(out)
    return idx.reshape(idx.shape[0], -1)


@partial(jax.jit, static_argnums=(3, 4))
def _decode_codes(params, codebook, idx, patch, grid):
    z = codebook[idx].reshape(idx.shape[0], grid, grid, -1)
    return jnp.clip(decode(params, z, patch), 0, 1)


def detokenize(params, vq, idx, patch, grid, batch=1024):
    """Code indices (N, h*w) -> images, decoded in batches."""
    return jnp.concatenate([_decode_codes(params, vq["codebook"], idx[i:i + batch], patch, grid)
                            for i in range(0, len(idx), batch)])

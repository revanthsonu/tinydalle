"""From-scratch building blocks: parameter init, layers, AdamW, schedules.

Parameters are plain nested dicts of jnp arrays (pytrees), so jax.grad,
jax.jit and jax.tree_util work on them directly. No Flax / Optax.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp


# ----------------------------------------------------------------- layers -- #
def dense_init(key, d_in, d_out, scale=1.0):
    w = jax.random.normal(key, (d_in, d_out)) * (scale / math.sqrt(d_in))
    return {"w": w, "b": jnp.zeros((d_out,))}


def dense(p, x):
    return x @ p["w"] + p["b"]


def layernorm_init(d):
    return {"g": jnp.ones((d,)), "b": jnp.zeros((d,))}


def layernorm(p, x, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) * jax.lax.rsqrt(var + eps) * p["g"] + p["b"]


def conv_init(key, k, c_in, c_out, scale=1.0):
    w = jax.random.normal(key, (k, k, c_in, c_out)) * (scale / math.sqrt(k * k * c_in))
    return {"w": w, "b": jnp.zeros((c_out,))}


def conv2d(p, x, stride=1):
    """NHWC 'SAME' convolution."""
    y = jax.lax.conv_general_dilated(
        x, p["w"], (stride, stride), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
    )
    return y + p["b"]


# -------------------------------------------------------------- optimiser -- #
def adam_init(params):
    # Two separate trees: m and v must not share buffers (jit donates them).
    zeros = lambda: jax.tree_util.tree_map(jnp.zeros_like, params)
    return {"m": zeros(), "v": zeros(), "t": jnp.zeros((), jnp.int32)}


def global_norm(tree):
    return jnp.sqrt(sum(jnp.sum(x**2) for x in jax.tree_util.tree_leaves(tree)))


def clip_by_global_norm(grads, max_norm):
    n = global_norm(grads)
    scale = jnp.minimum(1.0, max_norm / (n + 1e-6))
    return jax.tree_util.tree_map(lambda g: g * scale, grads), n


def adamw_update(params, grads, state, lr, b1=0.9, b2=0.99, eps=1e-8, wd=0.0):
    """AdamW with bias correction. Weight decay hits only matrices/kernels
    (ndim >= 2), never biases, LayerNorm gains, or embeddings' 1-D params."""
    t = state["t"] + 1
    m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, state["m"], grads)
    v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, state["v"], grads)
    c1, c2 = 1 - b1**t, 1 - b2**t

    def upd(p, m, v):
        step = (m / c1) / (jnp.sqrt(v / c2) + eps)
        if p.ndim >= 2:
            step = step + wd * p
        return p - lr * step

    params = jax.tree_util.tree_map(upd, params, m, v)
    return params, {"m": m, "v": v, "t": t}


def warmup_cosine(step, base_lr, warmup, total, final_frac=0.1):
    step = jnp.asarray(step, jnp.float32)
    warm = base_lr * (step + 1) / warmup
    prog = jnp.clip((step - warmup) / max(1, total - warmup), 0.0, 1.0)
    cos = base_lr * (final_frac + (1 - final_frac) * 0.5 * (1 + jnp.cos(jnp.pi * prog)))
    return jnp.where(step < warmup, warm, cos)


def count_params(params):
    return sum(x.size for x in jax.tree_util.tree_leaves(params))

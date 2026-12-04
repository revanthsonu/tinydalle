"""Stages 4-7 — Multimodal sequences, transformer backbone, training, guided sampling.

Sequence layout (one shared vocabulary):

    position:  0 ........ L_t-1 | L_t  | L_t+1 ............. L_t+n_img
    token:     caption words    | BOI  | image codes c_0 ... c_{n-1}
    id range:  [0, V_text)      | V_t  | V_t + 1 + c

The model input is the sequence minus its last token. Loss is next-token
cross-entropy only on image positions (the caption is the condition, not a
target). The output head therefore predicts over the K image codes only.

Attention mask is a *prefix-LM* mask: caption tokens see each other
bidirectionally, and every image token sees the whole caption plus earlier
image tokens. <pad> keys are masked out.

Classifier-free guidance: during training the caption is replaced by an
all-<null> caption with probability p_uncond, so the same network learns
both p(x | text) and p(x). At sampling time,

    logits = logits_uncond + w * (logits_cond - logits_uncond)

w=0 is unconditional, w=1 is plain conditional, w>1 sharpens toward the
prompt at the cost of diversity.
"""
from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp

from . import nn


# ------------------------------------------------------------ layout ------ #
def layout(cfg):
    L_t, n_img = cfg["text_len"], cfg["n_img"]
    return {
        "boi": cfg["text_vocab"],
        "img_offset": cfg["text_vocab"] + 1,
        "vocab": cfg["text_vocab"] + 1 + cfg["codebook_size"],
        "T": L_t + n_img,              # model input length (full seq minus last token)
    }


def build_inputs(text, img, cfg):
    """text (B,L_t) ids, img (B,n_img) codes -> model input (B, L_t+n_img)."""
    lay = layout(cfg)
    boi = jnp.full((text.shape[0], 1), lay["boi"], text.dtype)
    return jnp.concatenate([text, boi, img[:, :-1] + lay["img_offset"]], axis=1)


def key_valid_mask(text, cfg, pad_id, total_len):
    """(B, total_len) bool: False on caption <pad> positions."""
    B = text.shape[0]
    return jnp.concatenate([text != pad_id, jnp.ones((B, total_len - cfg["text_len"]), bool)], 1)


def attn_mask(qpos, kpos, key_valid, L_t):
    """Prefix-LM mask -> (B, 1, Tq, Tk)."""
    causal = kpos[None, :] <= qpos[:, None]
    prefix = kpos[None, :] < L_t
    return (causal | prefix)[None, None] & key_valid[:, None, None, :]


# ------------------------------------------------------------ params ------ #
def init_transformer(key, cfg):
    lay = layout(cfg)
    d, nl = cfg["d_model"], cfg["n_layers"]
    ks = iter(jax.random.split(key, 8 + 4 * nl))
    resid_scale = 1 / math.sqrt(2 * nl)           # GPT-2 style residual init
    blocks = []
    for _ in range(nl):
        blocks.append({
            "ln1": nn.layernorm_init(d),
            "qkv": nn.dense_init(next(ks), d, 3 * d),
            "proj": nn.dense_init(next(ks), d, d, scale=resid_scale),
            "ln2": nn.layernorm_init(d),
            "fc": nn.dense_init(next(ks), d, cfg["mlp_ratio"] * d),
            "fc_out": nn.dense_init(next(ks), cfg["mlp_ratio"] * d, d, scale=resid_scale),
        })
    return {
        "tok_emb": 0.02 * jax.random.normal(next(ks), (lay["vocab"], d)),
        "pos_emb": 0.02 * jax.random.normal(next(ks), (lay["T"], d)),
        "mod_emb": 0.02 * jax.random.normal(next(ks), (2, d)),   # 0=text, 1=image
        "blocks": blocks,
        "ln_f": nn.layernorm_init(d),
        "head": nn.dense_init(next(ks), d, cfg["codebook_size"]),
    }


# ------------------------------------------------------------ forward ----- #
def multi_head_attention(p, x, mask, n_heads, cache=None, pos=0):
    """x (B,T,D). With a cache (k,v each (B,H,Tmax,hd)), the new keys/values
    are written at [pos, pos+T) and attention runs over the whole buffer;
    the mask keeps unwritten slots invisible."""
    B, T, D = x.shape
    hd = D // n_heads
    qkv = nn.dense(p["qkv"], x).reshape(B, T, 3, n_heads, hd)
    q, k, v = (qkv[:, :, i].transpose(0, 2, 1, 3) for i in range(3))   # (B,H,T,hd)
    if cache is not None:
        ck = jax.lax.dynamic_update_slice(cache[0], k, (0, 0, pos, 0))
        cv = jax.lax.dynamic_update_slice(cache[1], v, (0, 0, pos, 0))
        k, v, cache = ck, cv, (ck, cv)
    scores = jnp.einsum("bhqd,bhkd->bhqk", q, k) / math.sqrt(hd)
    scores = jnp.where(mask, scores, -1e30)
    w = jax.nn.softmax(scores, axis=-1)
    out = jnp.einsum("bhqk,bhkd->bhqd", w, v).transpose(0, 2, 1, 3).reshape(B, T, D)
    return nn.dense(p["proj"], out), cache


def forward(params, tokens, key_valid, cfg, pos=0, cache=None):
    """tokens (B,T) at absolute positions [pos, pos+T). Returns image-code
    logits (B,T,K) and the updated cache (or None)."""
    B, T = tokens.shape
    L_t = cfg["text_len"]
    qpos = pos + jnp.arange(T)
    x = (params["tok_emb"][tokens] + params["pos_emb"][qpos]
         + params["mod_emb"][(qpos >= L_t).astype(jnp.int32)])
    kpos = jnp.arange(key_valid.shape[1])
    mask = attn_mask(qpos, kpos, key_valid, L_t)
    new_cache = []
    for i, b in enumerate(params["blocks"]):
        h = nn.layernorm(b["ln1"], x)
        a, c = multi_head_attention(b, h, mask, cfg["n_heads"],
                                    None if cache is None else cache[i], pos)
        x = x + a
        x = x + nn.dense(b["fc_out"], jax.nn.gelu(nn.dense(b["fc"], nn.layernorm(b["ln2"], x))))
        new_cache.append(c)
    logits = nn.dense(params["head"], nn.layernorm(params["ln_f"], x))
    return logits, (None if cache is None else new_cache)


def image_nll(params, text, img, cfg, pad_id):
    """Mean next-token NLL (nats) over image positions. Also returns per-example."""
    inp = build_inputs(text, img, cfg)
    kv = key_valid_mask(text, cfg, pad_id, inp.shape[1])
    logits, _ = forward(params, inp, kv, cfg)
    logits = logits[:, cfg["text_len"]:]                         # (B, n_img, K)
    logp = jax.nn.log_softmax(logits, -1)
    nll = -jnp.take_along_axis(logp, img[..., None], -1)[..., 0]
    return nll.mean(), nll.mean(1)


# ------------------------------------------------------------ training ---- #
def make_train_step(cfg, pad_id, null_id):
    def loss_fn(params, text, img):
        return image_nll(params, text, img, cfg, pad_id)[0]

    @partial(jax.jit, donate_argnums=(0, 1))
    def step(params, opt, text, img, key, it):
        # Condition dropout for classifier-free guidance.
        drop = jax.random.bernoulli(key, cfg["p_uncond"], (text.shape[0],))
        text = jnp.where(drop[:, None], null_id, text)
        loss, g = jax.value_and_grad(loss_fn)(params, text, img)
        g, gnorm = nn.clip_by_global_norm(g, 1.0)
        lr = nn.warmup_cosine(it, cfg["lr"], cfg["warmup"], cfg["steps"])
        params, opt = nn.adamw_update(params, g, opt, lr, b2=0.95, wd=cfg["weight_decay"])
        return params, opt, {"loss": loss, "gnorm": gnorm, "lr": lr}

    return step


def make_eval_nll(cfg, pad_id):
    f = jax.jit(lambda p, t, i: image_nll(p, t, i, cfg, pad_id)[1])

    def run(params, text, img, batch=256):
        out = [f(params, text[i:i + batch], img[i:i + batch]) for i in range(0, len(text), batch)]
        return float(jnp.concatenate(out).mean())
    return run


# ------------------------------------------------------------ sampling ---- #
def init_cache(cfg, B):
    hd = cfg["d_model"] // cfg["n_heads"]
    T = layout(cfg)["T"]
    z = jnp.zeros((B, cfg["n_heads"], T, hd))
    return [(z, z) for _ in range(cfg["n_layers"])]


def cond_nucleus_mask(cond_logits, top_p):
    """True for the smallest set of codes holding top_p of the *conditional*
    probability mass. Applying guidance only inside this set stops w > 1 from
    amplifying codes that both branches consider near-impossible: in that tail
    (cond - uncond) is mostly noise, and multiplying noise by w gives the
    scattered junk tokens seen at high guidance."""
    probs = jax.nn.softmax(cond_logits, -1)
    sorted_p = jnp.sort(probs, -1)[:, ::-1]
    cum = jnp.cumsum(sorted_p, -1)
    # threshold = probability of the last code needed to reach top_p
    n_keep = jnp.sum(cum - sorted_p < top_p, -1, keepdims=True)
    thresh = jnp.take_along_axis(sorted_p, n_keep - 1, -1)
    return probs >= thresh


def make_sampler(cfg, pad_id, null_id, top_k=None, cond_top_p=None):
    """Returns jitted sample(params, text (B,L_t), key, guidance, temperature)
    -> image codes (B, n_img). Uses a KV cache: one prefill of caption+BOI,
    then one token per step. Cond and uncond streams run as one batch of 2B.

    top_k:      keep the k highest guided logits.
    cond_top_p: apply guidance only among codes in the conditional model's
                top-p nucleus (see cond_nucleus_mask)."""
    lay = layout(cfg)
    L_t, n_img, T = cfg["text_len"], cfg["n_img"], lay["T"]

    def pick(logits, key, guidance, temperature):
        B = logits.shape[0] // 2
        cond, uncond = logits[:B], logits[B:]
        g = (uncond + guidance * (cond - uncond)) / temperature
        if cond_top_p is not None:
            g = jnp.where(cond_nucleus_mask(cond, cond_top_p), g, -jnp.inf)
        if top_k is not None:
            kth = jax.lax.top_k(g, top_k)[0][:, -1:]
            g = jnp.where(g < kth, -jnp.inf, g)
        return jax.random.categorical(key, g, axis=-1)

    @jax.jit
    def sample(params, text, key, guidance, temperature):
        B = text.shape[0]
        both = jnp.concatenate([text, jnp.full_like(text, null_id)], 0)
        kv = key_valid_mask(both, cfg, pad_id, T)
        prefix = jnp.concatenate([both, jnp.full((2 * B, 1), lay["boi"], both.dtype)], 1)
        logits, cache = forward(params, prefix, kv, cfg, pos=0, cache=init_cache(cfg, 2 * B))
        keys = jax.random.split(key, n_img)
        tok0 = pick(logits[:, -1], keys[0], guidance, temperature)

        def step(carry, xs):
            cache, prev = carry
            i, k = xs
            inp = jnp.concatenate([prev, prev])[:, None] + lay["img_offset"]
            logits, cache = forward(params, inp, kv, cfg, pos=L_t + 1 + i, cache=cache)
            nxt = pick(logits[:, 0], k, guidance, temperature)
            return (cache, nxt), nxt

        _, rest = jax.lax.scan(step, (cache, tok0), (jnp.arange(n_img - 1), keys[1:]))
        return jnp.concatenate([tok0[:, None], rest.T], 1)

    return sample

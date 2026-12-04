"""Stage 8 — Evaluation.

A generator is only as well evaluated as its judge, so this module trains a
judge first and reports how accurate that judge is:

1. Attribute classifier (the judge): a small CNN with five heads (size,
   colour, shape, vpos, hpos). It is trained on real images AND on their
   VQ-VAE reconstructions, because every generated image passes through the
   VQ decoder. Its accuracy on held-out reconstructions caps how much you
   can trust the generation scores.
2. Prompt fidelity: generate images for prompts, classify them, and report
   per-attribute and all-five-correct accuracy. Seen and held-out attribute
   combinations are reported separately.
3. Fréchet distance in the classifier's feature space ("FID-lite"). The VQ
   reconstructions give the floor: generated images cannot beat the decoder
   that draws them.
4. Diversity: mean pairwise pixel distance between samples of the same
   prompt, against the same quantity for real images.
5. Likelihood: bits per image token, conditional vs unconditional. The gap
   is how many bits the caption tells the model about the image.
"""
from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import data, nn

ATTR_NAMES = list(data.ATTRS)
N_CLASSES = [len(v) for v in data.ATTRS.values()]


# ------------------------------------------------------- classifier ------- #
def init_classifier(key, img_size, feat=128):
    ks = jax.random.split(key, 5 + len(N_CLASSES))
    s = img_size // 4
    return {
        "c1": nn.conv_init(ks[0], 3, 3, 32),
        "c2": nn.conv_init(ks[1], 3, 32, 64),
        "c3": nn.conv_init(ks[2], 3, 64, 64),
        "fc": nn.dense_init(ks[3], s * s * 64, feat),
        "heads": [nn.dense_init(ks[5 + i], feat, n) for i, n in enumerate(N_CLASSES)],
    }


def classifier_features(p, x):
    h = jax.nn.gelu(nn.conv2d(p["c1"], x * 2 - 1))
    h = jax.nn.gelu(nn.conv2d(p["c2"], h, stride=2))
    h = jax.nn.gelu(nn.conv2d(p["c3"], h, stride=2))
    return jax.nn.gelu(nn.dense(p["fc"], h.reshape(h.shape[0], -1)))


def classifier_logits(p, x):
    f = classifier_features(p, x)
    return [nn.dense(h, f) for h in p["heads"]], f


def train_classifier(key, images, labels, img_size, steps=1500, batch=128, lr=1e-3, log=print):
    """images: (N,S,S,3). labels: (N,5) int. Returns params."""
    params = init_classifier(key, img_size)
    opt = nn.adam_init(params)

    def loss_fn(p, x, y):
        logits, _ = classifier_logits(p, x)
        return sum(-jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(l), y[:, i:i + 1], 1))
                   for i, l in enumerate(logits))

    @jax.jit
    def step(p, opt, x, y, it):
        loss, g = jax.value_and_grad(loss_fn)(p, x, y)
        p, opt = nn.adamw_update(p, g, opt, nn.warmup_cosine(it, lr, 50, steps))
        return p, opt, loss

    rng = np.random.default_rng(0)
    for it in range(steps):
        b = rng.integers(0, len(images), batch)
        params, opt, loss = step(params, opt, jnp.asarray(images[b]), jnp.asarray(labels[b]), it)
        if it % 500 == 0 or it == steps - 1:
            log(f"  classifier step {it:5d}  loss {float(loss):.4f}")
    return params


def classify(params, images, batch=512):
    f = jax.jit(classifier_logits)
    preds, feats = [], []
    for i in range(0, len(images), batch):
        logits, feat = f(params, jnp.asarray(images[i:i + batch]))
        preds.append(np.stack([np.asarray(l.argmax(-1)) for l in logits], 1))
        feats.append(np.asarray(feat))
    return np.concatenate(preds), np.concatenate(feats)


def attribute_accuracy(pred, labels):
    out = {name: float((pred[:, i] == labels[:, i]).mean()) for i, name in enumerate(ATTR_NAMES)}
    out["all_correct"] = float((pred == labels).all(1).mean())
    return out


# ------------------------------------------------------- distances -------- #
def frechet_distance(f1, f2):
    """||mu1-mu2||^2 + Tr(S1 + S2 - 2 (S1^1/2 S2 S1^1/2)^1/2), numpy only."""
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    w, v = np.linalg.eigh(s1)
    s1_half = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    m = s1_half @ s2 @ s1_half
    tr_sqrt = np.sqrt(np.clip(np.linalg.eigvalsh((m + m.T) / 2), 0, None)).sum()
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * tr_sqrt)


def within_group_diversity(images, groups):
    """Mean pairwise RMS pixel distance between images sharing a group id."""
    flat = images.reshape(len(images), -1)
    vals = []
    for g in np.unique(groups):
        x = flat[groups == g]
        if len(x) < 2:
            continue
        d = np.sqrt(((x[:, None] - x[None]) ** 2).mean(-1))
        vals.append(d[np.triu_indices(len(x), 1)].mean())
    return float(np.mean(vals))


def labels_matrix(lbl_dict):
    return np.stack([lbl_dict[k] for k in ATTR_NAMES], 1)


def prompt_set(combos, n_per, tok, seed):
    """n_per prompts per combo, random templates. Returns tokens, labels, group ids."""
    rng = np.random.default_rng(seed)
    caps, labels, groups = [], [], []
    for gi, c in enumerate(combos):
        for _ in range(n_per):
            caps.append(data.caption(c, rng))
            labels.append([data.ATTRS[k].index(c[k]) for k in ATTR_NAMES])
            groups.append(gi)
    return tok.encode_batch(caps), np.array(labels), np.array(groups), caps


def bits(nats):
    return nats / math.log(2)

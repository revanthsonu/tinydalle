"""Correctness checks. Run: python -m tests.test_core (from the repo root)."""
import jax
import jax.numpy as jnp
import numpy as np

from tinydalle import data, transformer as tf, vqvae


def test_patchify_roundtrip():
    x = jax.random.uniform(jax.random.PRNGKey(0), (2, 24, 24, 3))
    p = vqvae.patchify(x, 4)
    assert p.shape == (2, 6, 6, 48)
    # patch (0,1) must be exactly pixels rows 0:4, cols 4:8
    np.testing.assert_allclose(p[0, 0, 1], x[0, 0:4, 4:8].reshape(-1))
    np.testing.assert_allclose(vqvae.unpatchify(p, 4), x)


def test_quantize_is_nearest():
    k1, k2 = jax.random.split(jax.random.PRNGKey(1))
    z = jax.random.normal(k1, (3, 5, 8))
    cb = jax.random.normal(k2, (16, 8))
    zq, idx = vqvae.quantize(z, cb)
    brute = jnp.argmin(((z[..., None, :] - cb) ** 2).sum(-1), -1)
    assert (idx == brute).all()
    np.testing.assert_allclose(zq, cb[brute], rtol=1e-6)


def _small_cfg():
    tok = data.Tokenizer()
    return tok, dict(text_len=tok.max_len, n_img=9, text_vocab=tok.vocab_size,
                     codebook_size=32, d_model=32, n_heads=4, n_layers=2, mlp_ratio=4)


def test_kv_cache_matches_full_forward():
    tok, cfg = _small_cfg()
    params = tf.init_transformer(jax.random.PRNGKey(2), cfg)
    text = jnp.asarray(tok.encode_batch(["a small red circle at top left",
                                         "top right : large blue cross"]))
    img = jax.random.randint(jax.random.PRNGKey(3), (2, cfg["n_img"]), 0, cfg["codebook_size"])
    inp = tf.build_inputs(text, img, cfg)
    T = inp.shape[1]
    kv = tf.key_valid_mask(text, cfg, tok.pad_id, T)
    full, _ = tf.forward(params, inp, kv, cfg)

    L = cfg["text_len"] + 1
    cache = tf.init_cache(cfg, 2)
    pre, cache = tf.forward(params, inp[:, :L], kv, cfg, pos=0, cache=cache)
    steps = [pre]
    for t in range(L, T):
        o, cache = tf.forward(params, inp[:, t:t + 1], kv, cfg, pos=t, cache=cache)
        steps.append(o)
    np.testing.assert_allclose(jnp.concatenate(steps, 1), full, atol=1e-5)


def test_no_future_leakage():
    """Changing image token j must not change logits at positions <= j."""
    tok, cfg = _small_cfg()
    params = tf.init_transformer(jax.random.PRNGKey(4), cfg)
    text = jnp.asarray(tok.encode_batch(["a small red circle at top left"]))
    img = jnp.zeros((1, cfg["n_img"]), jnp.int32)
    img2 = img.at[0, 4].set(7)
    kv = tf.key_valid_mask(text, cfg, tok.pad_id, cfg["text_len"] + cfg["n_img"])
    a, _ = tf.forward(params, tf.build_inputs(text, img, cfg), kv, cfg)
    b, _ = tf.forward(params, tf.build_inputs(text, img2, cfg), kv, cfg)
    pos_of_img4 = cfg["text_len"] + 1 + 4
    np.testing.assert_allclose(a[:, :pos_of_img4], b[:, :pos_of_img4], atol=1e-6)
    assert not np.allclose(a[:, pos_of_img4:], b[:, pos_of_img4:])


def test_heldout_split_covers_pairs():
    train, held = data.split_combos(16)
    assert len(held) == 16 and len(train) == 192 - 16
    tk = {data.combo_key(c) for c in train}
    assert not any(data.combo_key(h) in tk for h in held)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)

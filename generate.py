"""Generate images from a trained checkpoint.

    python generate.py --prompt "a large blue triangle at bottom left" --guidance 3 --n 8
    python generate.py --prompt "top right : small yellow cross" --guidance 0 1 2 4

Prompts must use the training vocabulary (see data.TEMPLATES / data.ATTRS).
"""
import argparse
import pickle

import jax
import jax.numpy as jnp
import numpy as np

from tinydalle import data, plots, transformer as tf, vqvae


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/default/checkpoint.pkl")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--guidance", type=float, nargs="+", default=[3.0])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--cond-top-p", type=float, default=0.8, help="1.0 = plain CFG")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="samples.png")
    args = ap.parse_args()

    with open(args.ckpt, "rb") as f:
        ck = pickle.load(f)
    tok = data.Tokenizer(ck["text_len"])
    try:
        ids = tok.encode(args.prompt)
    except KeyError as e:
        raise SystemExit(f"unknown word {e}. Vocabulary: {', '.join(tok.itos[2:])}")

    tc, vc = ck["tf_cfg"], ck["vq_cfg"]
    grid = ck["img_size"] // vc["patch"]
    sampler = tf.make_sampler(tc, tok.pad_id, tok.null_id, top_k=args.top_k,
                              cond_top_p=None if args.cond_top_p >= 1 else args.cond_top_p)
    text = jnp.asarray(np.repeat(ids[None], args.n, 0))
    key = jax.random.PRNGKey(args.seed)
    rows = []
    for g in args.guidance:
        key, k = jax.random.split(key)
        codes = sampler(ck["tf_params"], text, k, g, args.temperature)
        rows.append(np.asarray(vqvae.detokenize(ck["vq_params"], ck["vq_state"], codes, vc["patch"], grid)))
    cells = np.stack(rows)[None]                     # (1, n_scales, n, S, S, 3)
    plots.guidance_grid(cells, [args.prompt], args.guidance, n_seen=1, path=args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

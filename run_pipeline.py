"""End-to-end pipeline: data -> VQ-VAE -> tokens -> transformer -> guided samples -> eval.

    python run_pipeline.py                 # full run (~25 min on a 2-core CPU, ~2-3 min on a GPU)
    python run_pipeline.py --quick         # smoke test, ~2 min on CPU
    python run_pipeline.py --out runs/exp1 --tf-steps 6000

Writes to --out: checkpoint.pkl, metrics.json, log.txt and figures/*.png
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np

from tinydalle import data, evaluate as ev, nn, plots, transformer as tf, vqvae

CONFIG = {
    "seed": 0,
    "img_size": 24,
    "n_train": 30000,
    "n_val": 2000,
    "n_heldout_combos": 16,
    "vq": {"patch": 4, "hidden": 64, "latent_dim": 16, "n_blocks": 2, "codebook_size": 256,
           "beta": 0.25, "lr": 2e-3, "warmup": 100, "steps": 3000, "batch": 128,
           "ema_decay": 0.99, "dead_thresh": 1.0, "restart_every": 25, "restart_until": 0.8},
    "tf": {"d_model": 128, "n_heads": 4, "n_layers": 4, "mlp_ratio": 4, "p_uncond": 0.15,
           "lr": 1e-3, "warmup": 200, "steps": 4000, "batch": 64, "weight_decay": 0.01,
           "eval_every": 500},
    "clf_steps": 1500,
    "eval": {"guidance": [0.0, 1.0, 2.0, 3.0, 5.0], "n_per_seen": 4, "n_per_heldout": 16,
             "temperature": 1.0, "top_k": None, "cond_top_p": 0.8, "sample_batch": 256},
}

QUICK = {"n_train": 4000, "n_val": 500, "vq": {"steps": 400}, "tf": {"steps": 300, "eval_every": 150},
         "clf_steps": 300, "eval": {"guidance": [0.0, 1.0, 3.0], "n_per_seen": 2, "n_per_heldout": 4}}


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) else v
    return out


class Logger:
    def __init__(self, path):
        self.f = open(path, "w")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


def to_numpy(tree):
    return jax.tree_util.tree_map(np.asarray, tree)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/default")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tf-steps", type=int)
    ap.add_argument("--vq-steps", type=int)
    args = ap.parse_args()

    cfg = merge(CONFIG, QUICK) if args.quick else copy.deepcopy(CONFIG)
    if args.tf_steps:
        cfg["tf"]["steps"] = args.tf_steps
    if args.vq_steps:
        cfg["vq"]["steps"] = args.vq_steps
    os.makedirs(os.path.join(args.out, "figures"), exist_ok=True)
    log = Logger(os.path.join(args.out, "log.txt"))
    fig = lambda name: os.path.join(args.out, "figures", name)
    t_start = time.time()
    key = jax.random.PRNGKey(cfg["seed"])
    metrics = {"config": cfg}

    # ---------------------------------------------------- 1. dataset ------- #
    log("== 1. Toy multimodal dataset")
    tok = data.Tokenizer()
    train_combos, held_combos = data.split_combos(cfg["n_heldout_combos"], cfg["seed"])
    S = cfg["img_size"]
    train = data.make_split(train_combos, cfg["n_train"], S, tok, seed=1)
    val = data.make_split(train_combos, cfg["n_val"], S, tok, seed=2)
    held = data.make_split(held_combos, cfg["n_val"] // 2, S, tok, seed=3)
    log(f"  vocab {tok.vocab_size} words, caption length {tok.max_len}, "
        f"{len(train_combos)} train combos, {len(held_combos)} held out")
    log("  held-out:", [data.canonical_caption(c) for c in held_combos[:4]], "...")
    plots.dataset_grid(train.images[:16], train.captions[:16], fig("01_dataset.png"))

    # ---------------------------------------------------- 2-3. VQ-VAE ------ #
    log("== 2-3. Patch encoder/decoder + vector quantisation")
    vc = cfg["vq"]
    key, k_init, k_cb = jax.random.split(key, 3)
    vq_params = vqvae.init_vqvae(k_init, vc)
    vq_opt = nn.adam_init(vq_params)
    vq_state = vqvae.init_vq_state(
        k_cb, vqvae.encode(vq_params, jnp.asarray(train.images[:512]), vc["patch"]),
        vc["codebook_size"])
    log(f"  VQ-VAE params: {nn.count_params(vq_params):,}  codebook {vc['codebook_size']}x{vc['latent_dim']}")
    vq_step = vqvae.make_train_step(vc)
    rng = np.random.default_rng(cfg["seed"])
    vq_hist = []
    for it in range(vc["steps"]):
        x = jnp.asarray(train.images[rng.integers(0, len(train.images), vc["batch"])])
        key, k = jax.random.split(key)
        restart = (it % vc["restart_every"] == 0) and it < vc["restart_until"] * vc["steps"]
        vq_params, vq_opt, vq_state, m = vq_step(vq_params, vq_opt, vq_state, x, k, it, restart)
        if it % 100 == 0 or it == vc["steps"] - 1:
            m = {k: float(v) for k, v in m.items()}
            m["active_codes"] = int((vq_state["ema_count"] > 0.5).sum())
            vq_hist.append({"step": it, **m})
            if it % 500 == 0 or it == vc["steps"] - 1:
                log(f"  vq step {it:5d}  rec {m['rec']:.5f}  commit {m['commit']:.5f}  "
                    f"active codes {m['active_codes']}  restarted {int(m['restarted'])}")

    P, grid = vc["patch"], S // vc["patch"]
    tok_train = vqvae.tokenize_images(vq_params, vq_state, train.images, P)
    tok_val = vqvae.tokenize_images(vq_params, vq_state, val.images, P)
    tok_held = vqvae.tokenize_images(vq_params, vq_state, held.images, P)
    rec_val = np.asarray(vqvae.detokenize(vq_params, vq_state, tok_val, P, grid))
    fg = val.images.max(-1) > 0.05
    usage = np.bincount(np.asarray(tok_train).ravel(), minlength=vc["codebook_size"]) / tok_train.size
    metrics["vqvae"] = {
        "val_mse": float(((rec_val - val.images) ** 2).mean()),
        "val_psnr_db": float(10 * np.log10(1 / ((rec_val - val.images) ** 2).mean())),
        "val_foreground_mse": float(((rec_val - val.images) ** 2).mean(-1)[fg].mean()),
        "codes_used_on_train": int((usage > 0).sum()),
        "code_perplexity_train": float(np.exp(-(usage[usage > 0] * np.log(usage[usage > 0])).sum())),
        "tokens_per_image": int(grid * grid),
    }
    log("  ", metrics["vqvae"])
    plots.recon_grid(val.images[:12], rec_val[:12], fig("02_vq_reconstructions.png"))
    plots.codebook_usage(usage, fig("03_codebook_usage.png"))

    # ---------------------------------------------------- 4-6. transformer - #
    log("== 4-6. Multimodal sequences, transformer, training")
    tc = {**cfg["tf"], "text_len": tok.max_len, "n_img": grid * grid,
          "text_vocab": tok.vocab_size, "codebook_size": vc["codebook_size"]}
    lay = tf.layout(tc)
    log(f"  sequence: {tok.max_len} text + 1 BOI + {grid*grid} image = {tok.max_len+1+grid*grid} tokens; "
        f"shared vocab {lay['vocab']}")
    key, k = jax.random.split(key)
    tf_params = tf.init_transformer(k, tc)
    tf_opt = nn.adam_init(tf_params)
    log(f"  transformer params: {nn.count_params(tf_params):,}")
    tf_step = tf.make_train_step(tc, tok.pad_id, tok.null_id)
    eval_nll = tf.make_eval_nll(tc, tok.pad_id)
    train_text, train_img = jnp.asarray(train.tokens), jnp.asarray(tok_train)
    tf_hist, t0 = [], time.time()
    for it in range(tc["steps"]):
        b = rng.integers(0, len(train_text), tc["batch"])
        key, k = jax.random.split(key)
        tf_params, tf_opt, m = tf_step(tf_params, tf_opt, train_text[b], train_img[b], k, it)
        if it % 50 == 0:
            tf_hist.append({"step": it, "loss": float(m["loss"])})
        if (it + 1) % tc["eval_every"] == 0 or it == tc["steps"] - 1:
            v = eval_nll(tf_params, jnp.asarray(val.tokens), tok_val)
            tf_hist[-1]["val_nll"] = v
            log(f"  tf step {it+1:5d}  train {float(m['loss']):.4f}  val {v:.4f} nats/token  "
                f"lr {float(m['lr']):.2e}  {time.time()-t0:.0f}s")

    nll = {
        "val_cond": eval_nll(tf_params, jnp.asarray(val.tokens), tok_val),
        "val_uncond": eval_nll(tf_params, jnp.asarray(tok.null(len(val.tokens))), tok_val),
        "heldout_cond": eval_nll(tf_params, jnp.asarray(held.tokens), tok_held),
        "heldout_uncond": eval_nll(tf_params, jnp.asarray(tok.null(len(held.tokens))), tok_held),
    }
    metrics["likelihood_bits_per_token"] = {k: ev.bits(v) for k, v in nll.items()}
    # The caption is a function of 5 attributes, so it carries at most
    # log2(#combos) bits about the image. A measured gap above that bound
    # means the unconditional (<null>) branch is underfit, not that captions
    # are more informative.
    metrics["nll_gap_bits_per_image"] = {
        "seen": ev.bits(nll["val_uncond"] - nll["val_cond"]) * grid * grid,
        "heldout": ev.bits(nll["heldout_uncond"] - nll["heldout_cond"]) * grid * grid,
        "max_possible_if_uncond_were_optimal": float(np.log2(len(train_combos))),
    }
    log("   bits per image token:", {k: round(v, 3) for k, v in metrics["likelihood_bits_per_token"].items()})
    log("   NLL gap uncond - cond (bits/image):", {k: round(v, 2) for k, v in metrics["nll_gap_bits_per_image"].items()})
    plots.training_curves(vq_hist, tf_hist, fig("04_training_curves.png"))

    # ---------------------------------------------------- 8a. judge -------- #
    log("== 8a. Attribute classifier (the judge)")
    rec_train = np.asarray(vqvae.detokenize(vq_params, vq_state, tok_train, P, grid))
    clf_x = np.concatenate([train.images, rec_train])
    clf_y = np.concatenate([ev.labels_matrix(train.labels)] * 2)
    key, k = jax.random.split(key)
    clf = ev.train_classifier(k, clf_x, clf_y, S, steps=cfg["clf_steps"], log=log)
    pred_real, feat_real = ev.classify(clf, val.images)
    pred_rec, feat_rec = ev.classify(clf, rec_val)
    metrics["judge"] = {"acc_on_real_val": ev.attribute_accuracy(pred_real, ev.labels_matrix(val.labels)),
                        "acc_on_vq_recon_val": ev.attribute_accuracy(pred_rec, ev.labels_matrix(val.labels))}
    log("   judge all-correct: real", round(metrics["judge"]["acc_on_real_val"]["all_correct"], 4),
        " vq-recon", round(metrics["judge"]["acc_on_vq_recon_val"]["all_correct"], 4))
    fd_floor = ev.frechet_distance(feat_rec, feat_real)

    # ---------------------------------------------------- 7. sampling ------ #
    log("== 7. Classifier-free guided sampling")
    ec = cfg["eval"]
    samplers = {
        "plain": tf.make_sampler(tc, tok.pad_id, tok.null_id, top_k=ec["top_k"]),
        "cond_nucleus": tf.make_sampler(tc, tok.pad_id, tok.null_id, top_k=ec["top_k"],
                                        cond_top_p=ec["cond_top_p"]),
    }

    def generate(text_ids, guidance, key, variant="cond_nucleus"):
        sampler = samplers[variant]
        out, B = [], ec["sample_batch"]
        for i in range(0, len(text_ids), B):
            chunk = text_ids[i:i + B]
            n = len(chunk)
            if n < B:                                  # pad to keep one compiled shape
                chunk = np.concatenate([chunk, np.repeat(chunk[-1:], B - n, 0)])
            key, k = jax.random.split(key)
            codes = sampler(tf_params, jnp.asarray(chunk), k, guidance, ec["temperature"])
            out.append(np.asarray(vqvae.detokenize(vq_params, vq_state, codes, P, grid))[:n])
        return np.concatenate(out)

    seen_txt, seen_lbl, seen_grp, _ = ev.prompt_set(train_combos, ec["n_per_seen"], tok, 10)
    held_txt, held_lbl, held_grp, _ = ev.prompt_set(held_combos, ec["n_per_heldout"], tok, 11)
    real_div = ev.within_group_diversity(
        np.stack([data.render(c, S, np.random.default_rng(100 + j)) for c in held_combos
                  for j in range(ec["n_per_heldout"])]), held_grp)

    sweep = []
    for variant, g in [(v, g) for v in samplers for g in ec["guidance"]]:
        t0 = time.time()
        key, k1, k2 = jax.random.split(key, 3)
        img_seen = generate(seen_txt, g, k1, variant)
        img_held = generate(held_txt, g, k2, variant)
        p_seen, f_seen = ev.classify(clf, img_seen)
        p_held, _ = ev.classify(clf, img_held)
        row = {"variant": variant, "guidance": g,
               "seen": ev.attribute_accuracy(p_seen, seen_lbl),
               "heldout": ev.attribute_accuracy(p_held, held_lbl),
               "frechet_distance_seen": ev.frechet_distance(f_seen, feat_real),
               "diversity_heldout": ev.within_group_diversity(img_held, held_grp)}
        sweep.append(row)
        log(f"  {variant:12s} w={g:<4} all-correct seen {row['seen']['all_correct']:.3f}  "
            f"held-out {row['heldout']['all_correct']:.3f}  FD {row['frechet_distance_seen']:.2f}  "
            f"diversity {row['diversity_heldout']:.4f}  ({time.time()-t0:.0f}s, {len(img_seen)+len(img_held)} images)")
    metrics["guidance_sweep"] = sweep
    metrics["frechet_distance_floor_vq_recon"] = fd_floor
    metrics["real_diversity_heldout"] = real_div
    log(f"  FD floor (VQ recon vs real) {fd_floor:.2f}; real-image diversity {real_div:.4f}")
    plots.guidance_metrics(sweep, fd_floor, real_div, fig("06_guidance_metrics.png"))

    # Visual grid: 3 seen + 3 held-out prompts x guidance scales
    show = [data.canonical_caption(c) for c in train_combos[7::61][:3]] + \
           [data.canonical_caption(c) for c in held_combos[::5][:3]]
    ids = tok.encode_batch([s for s in show for _ in range(4)])
    for variant, name, title in [
            ("plain", "05a_guidance_grid_plain.png", "Plain classifier-free guidance"),
            ("cond_nucleus", "05b_guidance_grid_nucleus.png",
             f"Guidance inside the conditional top-{ec['cond_top_p']:g} nucleus")]:
        cells = []
        for g in ec["guidance"]:
            key, k = jax.random.split(key)
            cells.append(generate(ids, g, k, variant).reshape(len(show), 4, S, S, 3))
        plots.guidance_grid(np.stack(cells, 1), show, ec["guidance"], n_seen=3, path=fig(name),
                            title=title + ": 4 samples per prompt per guidance scale",
                            w0_is_uncond=(variant == "plain"))

    # ---------------------------------------------------- save ------------- #
    with open(os.path.join(args.out, "checkpoint.pkl"), "wb") as f:
        pickle.dump({"vq_params": to_numpy(vq_params), "vq_state": to_numpy(vq_state),
                     "tf_params": to_numpy(tf_params), "judge_params": to_numpy(clf),
                     "vq_cfg": vc, "tf_cfg": tc,
                     "img_size": S, "text_len": tok.max_len}, f)
    metrics["wall_clock_seconds"] = time.time() - t_start
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    log(f"== done in {metrics['wall_clock_seconds']/60:.1f} min -> {args.out}")


if __name__ == "__main__":
    main()
